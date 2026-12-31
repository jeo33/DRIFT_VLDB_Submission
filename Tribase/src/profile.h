#pragma once

#if defined(PROFILE_TIME)
#include <x86intrin.h>
static inline unsigned long long prof_cycles() { return __rdtsc(); }
#endif
