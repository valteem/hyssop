#include "gtest/gtest.h"

#include "Eigen/Dense"

#include "hyssop/util.h"

TEST(AdvancedInitialization, CommaInitializerMatrix) {

    Eigen::Matrix3i output;
    output << 1, 2, 3, 1, 2, 3, 1, 2, 3; // row-wise

    Eigen::Matrix3i expected {{1, 2, 3}, {1, 2, 3}, {1, 2, 3}};

    EXPECT_PRED2(MatricesApproxXi, output, expected);

}

TEST(AdvancedInitialization, CommaInitializerBlockMatrix) {

    Eigen::MatrixXi input {{2, 4}, {6, 8}};

    Eigen::MatrixXi output(4, 4);
    output << input, input *2, input/2, input;

    Eigen::MatrixXi expected {{2, 4, 4, 8}, {6, 8, 12, 16}, {1, 2, 2, 4}, {3, 4, 6, 8}};

    EXPECT_PRED2(MatricesApproxXi, output, expected);

}

TEST(AdvancedInitialization, ZeroInitializer) {

    Eigen::Matrix2i input = Eigen::Matrix2i::Zero();

    Eigen::Matrix2i expected {{0,0}, {0,0}};

    EXPECT_PRED2(MatricesApproxXi, input, expected);
    
}

TEST(AdvancedInitialization, ConstantInitializer) {

    Eigen::Matrix2i input = Eigen::Matrix2i::Constant(42);

    Eigen::Matrix2i expected {{42, 42}, {42, 42}};

    EXPECT_PRED2(MatricesApproxXi, input, expected);

}

TEST(AdvancedInitialization, RandomInitializer) {

    Eigen::Matrix2i input = Eigen::Matrix2i::Random();

    // Set expected matrix to  a set of arbitrary values, test that random matrix is not that particular matrix 
    Eigen::Matrix2i expected {{42, 42}, {42, 42}};

    EXPECT_PRED2(MatricesNotEqualXi, input, expected);

}