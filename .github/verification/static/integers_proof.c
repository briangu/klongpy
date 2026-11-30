#include <limits.h>
#include "integers.h"

extern kg_int nondet_int(void);

static unsigned trap_count;
static int trap_code;
static int trap_line;

void kg_trap(int code, int line) {
    ++trap_count;
    trap_code = code;
    trap_line = line;
}

int main(void) {
    __CPROVER_assert(sizeof(kg_int) * CHAR_BIT == VERIFY_INT_WIDTH, "integer profile width");
    __CPROVER_assert(sizeof(kg_float) * CHAR_BIT == VERIFY_FLOAT_WIDTH, "floating profile width");
    integers_t program;
    integers_init(&program);
    kg_int x = nondet_int();
    kg_int y = nondet_int();
    kg_uint ux = (kg_uint)x;
    kg_uint uy = (kg_uint)y;
    __CPROVER_assert((kg_uint)integers_sum(&program, x, y) == ux + uy, "sum modulo word width");
    __CPROVER_assert((kg_uint)integers_difference(&program, x, y) == ux - uy, "difference modulo word width");
    __CPROVER_assert((kg_uint)integers_product(&program, x, y) == ux * uy, "product modulo word width");
    __CPROVER_assert((kg_uint)integers_negative(&program, x) == (kg_uint)0 - ux, "negation modulo word width");
    __CPROVER_assert(integers_minimum(&program, x, y) == (x < y ? x : y), "signed minimum");
    __CPROVER_assert(integers_maximum(&program, x, y) == (x > y ? x : y), "signed maximum");
    __CPROVER_assert(integers_less(&program, x, y) == (x < y), "less than");
    __CPROVER_assert(integers_greater(&program, x, y) == (x > y), "greater than");
    __CPROVER_assert(integers_equal(&program, x, y) == (x == y), "integer equality");
    __CPROVER_assert(integers_same(&program, x, y) == (x == y), "integer match");
    kg_uint x2 = ux * ux;
    kg_uint x4 = x2 * x2;
    kg_uint x6 = x4 * x2;
    kg_uint x12 = x6 * x6;
    __CPROVER_assert((kg_uint)integers_powerZero(&program, x) == (kg_uint)1,
                     "constant exponent zero");
    __CPROVER_assert((kg_uint)integers_powerOne(&program, x) == ux,
                     "constant exponent one");
    __CPROVER_assert((kg_uint)integers_powerSix(&program, x) == x6,
                     "even constant exponent modulo word width");
    __CPROVER_assert((kg_uint)integers_powerThirteen(&program, x) == x12 * ux,
                     "odd constant exponent modulo word width");
    __CPROVER_assert(trap_count == 0, "total integer operations do not trap");

    kg_int quotient = integers_quotient(&program, x, y);
    if (y == 0) {
        __CPROVER_assert(trap_count == 1 && trap_code == KG_TRAP_DIV0 && trap_line == 11,
                         "division by zero reports the source operation once");
    } else {
        kg_int expected = x == KG_INT_MIN && y == -1 ? KG_INT_MIN : x / y;
        __CPROVER_assert(quotient == expected && trap_count == 0, "truncating signed division");
    }

    trap_count = 0;
    kg_int remainder = integers_remainder(&program, x, y);
    if (y == 0) {
        __CPROVER_assert(trap_count == 1 && trap_code == KG_TRAP_DIV0 && trap_line == 12,
                         "remainder by zero reports the source operation once");
    } else {
        kg_int expected = x == KG_INT_MIN && y == -1 ? 0 : x % y;
        __CPROVER_assert(remainder == expected && trap_count == 0, "signed remainder");
    }
}
