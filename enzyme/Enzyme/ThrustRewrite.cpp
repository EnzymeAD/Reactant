#include "ThrustRewrite.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Demangle/ItaniumDemangle.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Allocator.h"

#include <string>
#include <string_view>
#include <utility>

namespace {

using namespace llvm;

struct DemangleAllocator {
  BumpPtrAllocator Alloc;

  void reset() { Alloc.Reset(); }

  template <typename T, typename... Args> T *makeNode(Args &&...args) {
    return new (Alloc.Allocate(sizeof(T), alignof(T)))
        T(std::forward<Args>(args)...);
  }

  void *allocateNodeArray(size_t sz) {
    return Alloc.Allocate(sizeof(itanium_demangle::Node *) * sz,
                          alignof(itanium_demangle::Node *));
  }
};

const itanium_demangle::FunctionEncoding *
parseFunctionEncoding(itanium_demangle::ManglingParser<DemangleAllocator> &P) {
  using namespace llvm::itanium_demangle;
  const Node *root = P.parse();
  while (root && root->getKind() == Node::KDotSuffix) {
    static_cast<const DotSuffix *>(root)->match(
        [&](const Node *prefix, std::string_view) { root = prefix; });
  }
  if (!root || root->getKind() != Node::KFunctionEncoding)
    return nullptr;
  return static_cast<const FunctionEncoding *>(root);
}

bool hasEnclosingQualifier(const itanium_demangle::Node *N,
                           std::string_view target) {
  using namespace llvm::itanium_demangle;
  while (N) {
    if (N->getKind() == Node::KNameWithTemplateArgs) {
      N = static_cast<const NameWithTemplateArgs *>(N)->Name;
    } else if (N->getKind() == Node::KAbiTagAttr) {
      N = static_cast<const AbiTagAttr *>(N)->Base;
    } else if (N->getKind() == Node::KNestedName) {
      const auto *NN = static_cast<const NestedName *>(N);
      if (NN->Qual && NN->Qual->getBaseName() == target)
        return true;
      N = NN->Qual;
    } else {
      return N->getBaseName() == target;
    }
  }
  return false;
}

Type *extractSecondParamPtrElemTy(LLVMContext &Ctx,
                                  const itanium_demangle::FunctionEncoding *FE,
                                  Type *defaultTy) {
  using namespace llvm::itanium_demangle;
  NodeArray params = FE->getParams();
  if (params.size() < 2)
    return defaultTy;

  auto unwrap = [](const Node *N) {
    while (N) {
      if (N->getKind() == Node::KQualType)
        N = static_cast<const QualType *>(N)->getChild();
      else if (N->getKind() == Node::KForwardTemplateReference)
        N = static_cast<const ForwardTemplateReference *>(N)->Ref;
      else
        break;
    }
    return N;
  };

  const Node *param = unwrap(params[1]);
  if (!param || param->getKind() != Node::KPointerType)
    return defaultTy;
  const Node *pointee = unwrap(
      static_cast<const itanium_demangle::PointerType *>(param)->getPointee());
  if (!pointee || pointee->getKind() != Node::KNameType)
    return defaultTy;

  std::string_view elemName = static_cast<const NameType *>(pointee)->getName();
  return StringSwitch<Type *>(StringRef(elemName.data(), elemName.size()))
      .Cases({"long", "unsigned long", "long long", "unsigned long long"},
             Type::getInt64Ty(Ctx))
      .Cases({"int", "unsigned int"}, Type::getInt32Ty(Ctx))
      .Cases({"short", "unsigned short"}, Type::getInt16Ty(Ctx))
      .Cases({"char", "signed char", "unsigned char", "bool"},
             Type::getInt8Ty(Ctx))
      .Case("float", Type::getFloatTy(Ctx))
      .Case("double", Type::getDoubleTy(Ctx))
      .Default(defaultTy);
}

IRBuilder<> resetFnBody(Function *F) {
  F->deleteBody();
  F->setComdat(nullptr);
  F->setLinkage(Function::InternalLinkage);
  F->addFnAttr(Attribute::NoUnwind);
  return IRBuilder<>(BasicBlock::Create(F->getContext(), "entry", F));
}

} // namespace

void rewriteThrustForNonGpuBackends(llvm::Module &M) {
  LLVMContext &Ctx = M.getContext();
  PointerType *PtrTy = PointerType::getUnqual(Ctx);
  unsigned synthKernelId = 0;

  SmallVector<Function *> funcsToProcess;
  for (Function &F : M) {
    if (!F.isDeclaration())
      funcsToProcess.push_back(&F);
  }

  for (Function *F : funcsToProcess) {
    StringRef name = F->getName();
    if (!name.starts_with("_Z") || !name.contains("cuda_cub"))
      continue;

    itanium_demangle::ManglingParser<DemangleAllocator> parser(name.begin(),
                                                               name.end());
    const itanium_demangle::FunctionEncoding *FE =
        parseFunctionEncoding(parser);
    if (!FE || !FE->getName() ||
        !hasEnclosingQualifier(FE->getName(), "thrust") ||
        !hasEnclosingQualifier(FE->getName(), "cuda_cub"))
      continue;

    std::string_view baseName = FE->getName()->getBaseName();
    if (baseName == "reduce_n_impl" && F->arg_size() >= 4) {
      Type *RetTy = F->getReturnType();
      if (!F->getArg(1)->getType()->isPointerTy() ||
          F->hasParamAttribute(1, Attribute::ByVal) ||
          (!RetTy->isIntegerTy() && !RetTy->isFloatingPointTy())) {
        IRBuilder<> B = resetFnBody(F);
        B.CreateRet(F->getArg(3));
        continue;
      }

      Type *ElemTy = extractSecondParamPtrElemTy(Ctx, FE, RetTy);
      IRBuilder<> B = resetFnBody(F);
      AllocaInst *dOutSlot = B.CreateAlloca(PtrTy, nullptr, "d_out_slot");
      AllocaInst *initSlot = B.CreateAlloca(RetTy, nullptr, "init_slot");
      AllocaInst *resSlot = B.CreateAlloca(RetTy, nullptr, "res_slot");
      B.CreateStore(F->getArg(3), initSlot);

      uint64_t retBytes = M.getDataLayout().getTypeAllocSize(RetTy);
      auto cudaMallocFn = M.getOrInsertFunction(
          "cudaMalloc",
          FunctionType::get(B.getInt32Ty(), {PtrTy, B.getInt64Ty()}, false));
      auto cudaMemcpyFn = M.getOrInsertFunction(
          "cudaMemcpy",
          FunctionType::get(B.getInt32Ty(),
                            {PtrTy, PtrTy, B.getInt64Ty(), B.getInt32Ty()},
                            false));
      auto cudaFreeFn = M.getOrInsertFunction(
          "cudaFree", FunctionType::get(B.getInt32Ty(), {PtrTy}, false));

      B.CreateCall(cudaMallocFn, {dOutSlot, B.getInt64(retBytes)});
      Value *dOut = B.CreateLoad(PtrTy, dOutSlot, "d_out");
      B.CreateCall(cudaMemcpyFn,
                   {dOut, initSlot, B.getInt64(retBytes), B.getInt32(1)});

      Function *KernelF = Function::Create(
          FunctionType::get(B.getVoidTy(), {PtrTy, B.getInt32Ty(), PtrTy},
                            false),
          Function::InternalLinkage,
          "reactant$__thrust_reduce_kernel_" + std::to_string(synthKernelId++),
          &M);
      KernelF->addFnAttr(Attribute::NoUnwind);
      {
        BasicBlock *KEntry = BasicBlock::Create(Ctx, "entry", KernelF);
        BasicBlock *KBody = BasicBlock::Create(Ctx, "body", KernelF);
        BasicBlock *KExit = BasicBlock::Create(Ctx, "exit", KernelF);
        IRBuilder<> KB(KEntry);
        auto getSReg = [&](StringRef sreg) {
          return M.getOrInsertFunction(
              sreg, FunctionType::get(KB.getInt32Ty(), {}, false));
        };
        Value *idx32 = KB.CreateAdd(
            KB.CreateMul(
                KB.CreateCall(getSReg("llvm.nvvm.read.ptx.sreg.ctaid.x"), {}),
                KB.CreateCall(getSReg("llvm.nvvm.read.ptx.sreg.ntid.x"), {})),
            KB.CreateCall(getSReg("llvm.nvvm.read.ptx.sreg.tid.x"), {}));
        KB.CreateCondBr(KB.CreateICmpSLT(idx32, KernelF->getArg(1)), KBody,
                        KExit);

        KB.SetInsertPoint(KBody);
        Value *elemVal = KB.CreateLoad(
            ElemTy,
            KB.CreateInBoundsGEP(ElemTy, KernelF->getArg(0),
                                 KB.CreateSExt(idx32, KB.getInt64Ty())));
        Value *castVal = elemVal;
        if (ElemTy != RetTy) {
          if (ElemTy->isIntegerTy() && RetTy->isIntegerTy())
            castVal = KB.CreateIntCast(elemVal, RetTy, /*isSigned=*/false);
          else if (ElemTy->isFloatingPointTy() && RetTy->isFloatingPointTy())
            castVal = KB.CreateFPCast(elemVal, RetTy);
        }
        KB.CreateAtomicRMW(RetTy->isFloatingPointTy() ? AtomicRMWInst::FAdd
                                                      : AtomicRMWInst::Add,
                           KernelF->getArg(2), castVal, MaybeAlign(),
                           AtomicOrdering::Monotonic);
        KB.CreateBr(KExit);

        KB.SetInsertPoint(KExit);
        KB.CreateRetVoid();
      }

      Value *numItems32 = B.CreateZExtOrTrunc(F->getArg(2), B.getInt32Ty());
      Value *gridX = B.CreateSDiv(B.CreateAdd(numItems32, B.getInt32(127)),
                                  B.getInt32(128));
      auto mlirLaunchFn =
          M.getOrInsertFunction("__mlir_cuda_caller_phase3",
                                FunctionType::get(B.getVoidTy(), {}, true));
      B.CreateCall(mlirLaunchFn,
                   {KernelF, gridX, B.getInt32(1), B.getInt32(1),
                    B.getInt32(128), B.getInt32(1), B.getInt32(1),
                    B.getInt64(0), ConstantPointerNull::get(PtrTy),
                    F->getArg(1), numItems32, dOut});
      B.CreateCall(cudaMemcpyFn,
                   {resSlot, dOut, B.getInt64(retBytes), B.getInt32(2)});
      B.CreateCall(cudaFreeFn, {dOut});
      B.CreateRet(B.CreateLoad(RetTy, resSlot));
    } else if (baseName == "count" && F->arg_size() == 4 &&
               F->getReturnType()->isIntegerTy()) {
      IRBuilder<> B = resetFnBody(F);
      B.CreateRet(ConstantInt::get(F->getReturnType(), 0));
    } else if (baseName == "smart_sort" || baseName == "inplace_partition") {
      IRBuilder<> B = resetFnBody(F);
      if (F->getReturnType()->isVoidTy())
        B.CreateRetVoid();
      else if (F->arg_size() >= 2 &&
               F->getArg(1)->getType() == F->getReturnType())
        B.CreateRet(F->getArg(1));
      else
        B.CreateRet(Constant::getNullValue(F->getReturnType()));
    }
  }
}
