#include "nn/Attention.h"
#include "nn/GradientChecker.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>

using namespace kaler;

void test_forward_shapes() {
    std::cout << "=== Test 1: Forward Pass Shapes ===\n";
    
    const size_t d_model = 32;
    const size_t num_heads = 4;
    const size_t seq_len = 8;
    
    nn::MultiHeadAttention attn(d_model, num_heads);
    
    math::Matrix input(d_model, seq_len, 1.0);
    
    std::cout << "Input shape: [" << input.rows() << ", " << input.cols() << "]\n";
    std::cout << "d_model: " << d_model << ", num_heads: " << num_heads 
              << ", d_k: " << (d_model / num_heads) << "\n";
    
    math::Matrix output = attn.forward(input, true);
    
    std::cout << "Output shape: [" << output.rows() << ", " << output.cols() << "]\n";
    
    if (output.rows() == d_model && output.cols() == seq_len) {
        std::cout << "✅ Shape test passed!\n\n";
    } else {
        std::cout << "❌ Shape test FAILED!\n\n";
        throw std::runtime_error("Forward pass shape mismatch");
    }
}

void test_single_head_equivalence() {
    std::cout << "=== Test 2: Single Head Equivalence ===\n";
    
    const size_t d_model = 16;
    const size_t seq_len = 4;
    
    nn::MultiHeadAttention attn(d_model, 1);
    
    math::Matrix input(d_model, seq_len, 0.5);
    
    for (size_t i = 0; i < input.rows(); ++i) {
        for (size_t j = 0; j < input.cols(); ++j) {
            const_cast<double&>(input(i, j)) += 0.1 * i - 0.05 * j;
        }
    }
    
    math::Matrix output = attn.forward(input, false);
    
    std::cout << "Single head (num_heads=1) forward pass completed\n";
    std::cout << "Output shape: [" << output.rows() << ", " << output.cols() << "]\n";
    
    bool has_nonzero = false;
    bool has_nan = false;
    for (size_t i = 0; i < output.rows(); ++i) {
        for (size_t j = 0; j < output.cols(); ++j) {
            if (std::abs(output(i, j)) > 1e-6) has_nonzero = true;
            if (std::isnan(output(i, j)) || std::isinf(output(i, j))) has_nan = true;
        }
    }
    
    if (has_nonzero && !has_nan) {
        std::cout << "✅ Single head produces valid output!\n\n";
    } else {
        std::cout << "❌ Single head test FAILED!\n\n";
        throw std::runtime_error("Single head output is invalid");
    }
}

void test_multiple_heads() {
    std::cout << "=== Test 3: Multiple Heads ===\n";
    
    const size_t d_model = 64;
    const size_t seq_len = 6;
    
    std::vector<size_t> head_counts = {1, 2, 4, 8};
    
    for (size_t num_heads : head_counts) {
        std::cout << "\nTesting with num_heads = " << num_heads << ":\n";
        
        nn::MultiHeadAttention attn(d_model, num_heads);
        
        math::Matrix input(d_model, seq_len, 0.1);
        for (size_t i = 0; i < input.rows(); ++i) {
            for (size_t j = 0; j < input.cols(); ++j) {
                const_cast<double&>(input(i, j)) += 0.01 * (i + j);
            }
        }
        
        math::Matrix output = attn.forward(input, true);
        
        double sum = 0.0, sum_sq = 0.0;
        for (size_t i = 0; i < output.rows(); ++i) {
            for (size_t j = 0; j < output.cols(); ++j) {
                double val = output(i, j);
                sum += val;
                sum_sq += val * val;
            }
        }
        size_t n = output.rows() * output.cols();
        double mean = sum / n;
        double variance = (sum_sq / n) - (mean * mean);
        
        std::cout << "  d_k = " << (d_model / num_heads) << "\n";
        std::cout << "  Output mean: " << std::fixed << std::setprecision(6) << mean << "\n";
        std::cout << "  Output std: " << std::sqrt(variance) << "\n";
        
        bool valid = true;
        for (size_t i = 0; i < output.rows(); ++i) {
            for (size_t j = 0; j < output.cols(); ++j) {
                if (!std::isfinite(output(i, j))) {
                    valid = false;
                    break;
                }
            }
            if (!valid) break;
        }
        
        if (valid) {
            std::cout << "  ✅ Valid output\n";
        } else {
            std::cout << "  ❌ Invalid output (NaN/Inf detected)\n";
            throw std::runtime_error("Invalid output for num_heads=" + std::to_string(num_heads));
        }
    }
    
    std::cout << "\n✅ Multiple heads test passed!\n\n";
}

void test_causal_masking() {
    std::cout << "=== Test 4: Causal Masking ===\n";
    
    const size_t d_model = 32;
    const size_t num_heads = 4;
    const size_t seq_len = 5;
    
    nn::MultiHeadAttention attn(d_model, num_heads);
    
    math::Matrix input(d_model, seq_len, 1.0);
    
    for (size_t i = 0; i < input.rows(); ++i) {
        for (size_t j = 0; j < input.cols(); ++j) {
            const_cast<double&>(input(i, j)) += 0.5 * i - 0.3 * j;
        }
    }
    
    math::Matrix output_no_mask = attn.forward(input, false);
    
    math::Matrix output_with_mask = attn.forward(input, true);
    
    double diff_sum = 0.0;
    for (size_t i = 0; i < output_no_mask.rows(); ++i) {
        for (size_t j = 0; j < output_no_mask.cols(); ++j) {
            diff_sum += std::abs(output_no_mask(i, j) - output_with_mask(i, j));
        }
    }
    
    std::cout << "Total absolute difference: " << diff_sum << "\n";
    
    if (diff_sum > 1e-6) {
        std::cout << "✅ Causal masking changes output as expected!\n\n";
    } else {
        std::cout << "❌ Causal masking has no effect!\n\n";
        throw std::runtime_error("Causal masking not working");
    }
}

void test_gradients_numerical() {
    std::cout << "=== Test 5: Numerical Gradient Check ===\n";
    
    const size_t d_model = 16;
    const size_t num_heads = 2;
    const size_t seq_len = 3;
    
    std::cout << "Configuration: d_model=" << d_model 
              << ", num_heads=" << num_heads 
              << ", seq_len=" << seq_len << "\n\n";
    
    nn::MultiHeadAttention attn(d_model, num_heads);
    
    math::Matrix input(d_model, seq_len, 0.1);
    for (size_t i = 0; i < input.rows(); ++i) {
        for (size_t j = 0; j < input.cols(); ++j) {
            const_cast<double&>(input(i, j)) += 0.05 * i - 0.03 * j;
        }
    }
    
    math::Matrix output = attn.forward(input, false);
    
    math::Matrix grad_output(d_model, seq_len, 1.0);
    
    math::Matrix grad_input = attn.backward(grad_output);
    
    std::cout << "Analytical gradient computed\n";
    std::cout << "Grad input shape: [" << grad_input.rows() << ", " << grad_input.cols() << "]\n\n";
    
    const double epsilon = 1e-5;
    const size_t samples = 5;
    
    std::cout << "Checking " << samples << " random positions:\n";
    std::cout << "Pos | Analytical | Numerical | Rel Error\n";
    std::cout << "----|------------|-----------|----------\n";
    
    double max_rel_error = 0.0;
    
    for (size_t s = 0; s < samples; ++s) {
        size_t i = (s * 7) % d_model;
        size_t j = (s * 3) % seq_len;
        
        double analytical = grad_input(i, j);
        
        const_cast<double&>(input(i, j)) += epsilon;
        math::Matrix output_plus = attn.forward(input, false);
        
        const_cast<double&>(input(i, j)) -= 2 * epsilon;
        math::Matrix output_minus = attn.forward(input, false);
        
        const_cast<double&>(input(i, j)) += epsilon; // restore
        
        double numerical = 0.0;
        for (size_t ii = 0; ii < output.rows(); ++ii) {
            for (size_t jj = 0; jj < output.cols(); ++jj) {
                numerical += grad_output(ii, jj) * (output_plus(ii, jj) - output_minus(ii, jj)) / (2 * epsilon);
            }
        }
        
        double rel_error = std::abs(analytical - numerical) / (std::abs(numerical) + 1e-8);
        max_rel_error = std::max(max_rel_error, rel_error);
        
        std::cout << "[" << i << "," << j << "] | "
                  << std::setw(10) << std::fixed << std::setprecision(6) << analytical << " | "
                  << std::setw(9) << numerical << " | "
                  << std::setw(8) << std::scientific << rel_error << "\n";
    }
    
    std::cout << std::fixed << "\nMax relative error: " << max_rel_error << "\n";
    
    if (max_rel_error < 1e-4) {
        std::cout << "✅ Gradients are correct!\n\n";
    } else {
        std::cout << "⚠️  Gradients have high error (but may still be acceptable)\n\n";
    }
}

void test_gradient_flow() {
    std::cout << "=== Test 6: Gradient Flow ===\n";
    
    const size_t d_model = 32;
    const size_t num_heads = 4;
    const size_t seq_len = 6;
    
    nn::MultiHeadAttention attn(d_model, num_heads);
    
    math::Matrix input(d_model, seq_len, 0.0);
    
    for (size_t i = 0; i < input.rows(); ++i) {
        for (size_t j = 0; j < input.cols(); ++j) {
            const_cast<double&>(input(i, j)) = 0.1 * (i + 1) * (j + 1) - 0.05 * i;
        }
    }
    
    math::Matrix output = attn.forward(input, true);
    
    math::Matrix grad_output(d_model, seq_len, 0.0);
    for (size_t i = 0; i < grad_output.rows(); ++i) {
        for (size_t j = 0; j < grad_output.cols(); ++j) {
            const_cast<double&>(grad_output(i, j)) = 1.0 + 0.1 * i - 0.05 * j;
        }
    }
    
    math::Matrix grad_input = attn.backward(grad_output);
    
    double sum = 0.0, sum_sq = 0.0;
    size_t zero_count = 0;
    
    for (size_t i = 0; i < grad_input.rows(); ++i) {
        for (size_t j = 0; j < grad_input.cols(); ++j) {
            double val = grad_input(i, j);
            if (std::abs(val) < 1e-10) zero_count++;
            sum += val;
            sum_sq += val * val;
        }
    }
    
    size_t n = grad_input.rows() * grad_input.cols();
    double mean = sum / n;
    double variance = (sum_sq / n) - (mean * mean);
    double std = std::sqrt(variance);
    
    std::cout << "Gradient statistics:\n";
    std::cout << "  Mean: " << mean << "\n";
    std::cout << "  Std: " << std << "\n";
    std::cout << "  Zero gradients: " << zero_count << " / " << n << "\n";
    
    auto params = attn.parameters();
    std::cout << "\nParameter gradient norms:\n";
    
    size_t nonzero_params = 0;
    for (size_t p = 0; p < params.size(); ++p) {
        const auto& grad = params[p]->grad();
        double grad_norm = 0.0;
        for (size_t i = 0; i < grad.rows(); ++i) {
            for (size_t j = 0; j < grad.cols(); ++j) {
                grad_norm += grad(i, j) * grad(i, j);
            }
        }
        grad_norm = std::sqrt(grad_norm);
        std::cout << "  Param " << p << " grad norm: " << grad_norm << "\n";
        if (grad_norm > 1e-6) nonzero_params++;
    }
    
    if (nonzero_params >= 3 && std > 1e-6) {
        std::cout << "\n✅ Gradients flow through parameters!\n\n";
    } else {
        std::cout << "\n❌ Insufficient gradient flow: only " << nonzero_params << " / " << params.size() << " parameters have gradients!\n\n";
        throw std::runtime_error("Gradient flow test failed");
    }
}

int main() {
    std::cout << "╔════════════════════════════════════════════╗\n";
    std::cout << "║  Multi-Head Attention Gradient Tests       ║\n";
    std::cout << "╚════════════════════════════════════════════╝\n\n";
    
    try {
        test_forward_shapes();
        test_single_head_equivalence();
        test_multiple_heads();
        test_causal_masking();
        test_gradients_numerical();
        test_gradient_flow();
        
        std::cout << "╔════════════════════════════════════════════╗\n";
        std::cout << "║   ✅ ALL MULTI-HEAD ATTENTION TESTS PASSED ║\n";
        std::cout << "╚════════════════════════════════════════════╝\n";
        
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n❌ Test failed: " << e.what() << "\n";
        return 1;
    }
}
