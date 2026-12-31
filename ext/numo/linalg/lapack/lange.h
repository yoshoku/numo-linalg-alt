#ifndef NUMO_LINALG_ALT_LAPACK_LANGE_H
#define NUMO_LINALG_ALT_LAPACK_LANGE_H 1

#include <lapacke.h>
#include <math.h>

#include <ruby.h>

#include <numo/narray.h>
#include <numo/template.h>

#include "lapack_util.h"

void define_linalg_lapack_lange(VALUE mLapack);

#endif /* NUMO_LINALG_ALT_LAPACK_LANGE_H */
