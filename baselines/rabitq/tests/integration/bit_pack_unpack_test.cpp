#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <rabitqlib/quantization/pack_excode.hpp>
#include <rabitqlib/utils/space.hpp>
#include <vector>

using namespace rabitqlib;

class BitPackUnpackTest : public ::testing::Test {
   protected:
    const size_t dim = 768;
    std::vector<float> query;
    std::vector<uint8_t> code;
    std::vector<uint8_t> compact_code;

    void SetUp() override {
        srand(42);

        query.resize(dim);
        for (size_t i = 0; i < dim; ++i) {
            query[i] = static_cast<float>((rand() * 100.0) / RAND_MAX);
        }

        code.resize(dim);
    }

    void PrepareData(size_t bits) {
        compact_code.resize(dim * bits / 8 + 1);

        for (size_t i = 0; i < dim; ++i) {
            code[i] = rand() % (1 << bits);
        }

        rabitqlib::quant::rabitq_impl::ex_bits::packing_rabitqplus_code(
            code.data(), compact_code.data(), dim, bits
        );
    }

    float CalculateExpected() const {
        float expected_result = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            expected_result += query[i] * static_cast<float>(code[i]);
        }
        return expected_result;
    }

    void ExpectIpNear(float result) const {
        float expected = CalculateExpected();
        ASSERT_NEAR(expected, result, std::max(0.1f, std::abs(expected) * 1e-6f));
    }
};


TEST_F(BitPackUnpackTest, ExCode1Bit) {
    PrepareData(1);

    float result =
        rabitqlib::excode_ipimpl::ip16_fxu1_avx(query.data(), compact_code.data(), dim);

    ExpectIpNear(result);
}

TEST_F(BitPackUnpackTest, ExCode2Bit) {
    PrepareData(2);

    float result =
        rabitqlib::excode_ipimpl::ip64_fxu2_avx(query.data(), compact_code.data(), dim);

    ExpectIpNear(result);
}

TEST_F(BitPackUnpackTest, ExCode3Bit) {
    PrepareData(3);

    float result =
        rabitqlib::excode_ipimpl::ip64_fxu3_avx(query.data(), compact_code.data(), dim);

    ExpectIpNear(result);
}

TEST_F(BitPackUnpackTest, ExCode4Bit) {
    PrepareData(4);

    float result =
        rabitqlib::excode_ipimpl::ip16_fxu4_avx(query.data(), compact_code.data(), dim);

    ExpectIpNear(result);
}

TEST_F(BitPackUnpackTest, ExCode5Bit) {
    PrepareData(5);

    float result =
        rabitqlib::excode_ipimpl::ip64_fxu5_avx(query.data(), compact_code.data(), dim);

    ExpectIpNear(result);
}

TEST_F(BitPackUnpackTest, ExCode6Bit) {
    PrepareData(6);

    float result =
        rabitqlib::excode_ipimpl::ip64_fxu6_avx(query.data(), compact_code.data(), dim);

    ExpectIpNear(result);
}

TEST_F(BitPackUnpackTest, ExCode7Bit) {
    PrepareData(7);

    float result =
        rabitqlib::excode_ipimpl::ip64_fxu7_avx(query.data(), compact_code.data(), dim);

    ExpectIpNear(result);
}
