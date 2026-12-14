// Unity build of the vm sources (the CE makefile compiles src/ only).
#include "../../vm/proto.cpp"
#include "../../vm/vm.cpp"
#ifdef VM_SIM
#include "../../vm/sim_store.cpp"
#else
#include "../../vm/link.cpp"
#endif
