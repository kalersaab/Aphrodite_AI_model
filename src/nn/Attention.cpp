#include "Attention.h"
#include <cmath>
#include <limits>

namespace kaler {
namespace nn {

MultiHeadAttention::MultiHeadAttention(size_t d_model, size_t num_heads)
    : d_model_(d_model)
    , num_heads_(num_heads)
    , cached_input_(1, 1, 0.0)
    , cached_q_(1, 1, 0.0)
    , cached_k_(1, 1, 0.0)
    , cached_v_(1, 1, 0.0)
    , use_causal_mask_(false) {
    
    if (d_model == 0 || num_heads == 0) {
        throw std::invalid_argument("d_model and num_heads must be positive");
    }
    if (d_model % num_heads != 0) {
        throw std::invalid_argument("d_model must be divisible by num_heads");
    }
    
    d_k_ = d_model / num_heads;
    
    for (size_t i = 0; i < num_heads_; ++i) {
        cached_q_heads_.emplace_back(1, 1, 0.0);
        cached_k_heads_.emplace_back(1, 1, 0.0);
        cached_v_heads_.emplace_back(1, 1, 0.0);
        cached_attn_weights_heads_.emplace_back(1, 1, 0.0);
        cached_attn_output_heads_.emplace_back(1, 1, 0.0);
    }
    
    q_proj_ = std::make_unique<Dense>(d_model, d_model, false);
    k_proj_ = std::make_unique<Dense>(d_model, d_model, false);
    v_proj_ = std::make_unique<Dense>(d_model, d_model, false);
    out_proj_ = std::make_unique<Dense>(d_model, d_model, false);
}

math::Matrix MultiHeadAttention::softmax_rows(const math::Matrix& x) {
    math::Matrix result(x.rows(), x.cols(), 0.0);
    
    for (size_t i = 0; i < x.rows(); ++i) {
        double max_val = x(i, 0);
        for (size_t j = 1; j < x.cols(); ++j) {
            max_val = std::max(max_val, x(i, j));
        }
        
        double sum = 0.0;
        for (size_t j = 0; j < x.cols(); ++j) {
            double val = std::exp(x(i, j) - max_val);
            const_cast<double&>(result(i, j)) = val;
            sum += val;
        }
        
        for (size_t j = 0; j < x.cols(); ++j) {
            const_cast<double&>(result(i, j)) /= sum;
        }
    }
    
    return result;
}

math::Matrix MultiHeadAttention::softmax_rows_backward(const math::Matrix& grad, const math::Matrix& probs) {
    math::Matrix grad_input(grad.rows(), grad.cols(), 0.0);
    
    for (size_t i = 0; i < grad.rows(); ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < grad.cols(); ++j) {
            sum += grad(i, j) * probs(i, j);
        }
        
        for (size_t j = 0; j < grad.cols(); ++j) {
            const_cast<double&>(grad_input(i, j)) = probs(i, j) * (grad(i, j) - sum);
        }
    }
    
    return grad_input;
}

math::Matrix MultiHeadAttention::apply_causal_mask(const math::Matrix& scores) {
    math::Matrix masked(scores.rows(), scores.cols(), 0.0);
    
    for (size_t i = 0; i < scores.rows(); ++i) {
        for (size_t j = 0; j < scores.cols(); ++j) {
            if (j <= i) {
                const_cast<double&>(masked(i, j)) = scores(i, j);
            } else {
                const_cast<double&>(masked(i, j)) = -1e9;
            }
        }
    }
    
    return masked;
}

std::vector<math::Matrix> MultiHeadAttention::split_heads(const math::Matrix& x) const {
    size_t seq_len = x.cols();
    std::vector<math::Matrix> heads;
    heads.reserve(num_heads_);
    
    for (size_t h = 0; h < num_heads_; ++h) {
        math::Matrix head(d_k_, seq_len, 0.0);
        
        for (size_t i = 0; i < d_k_; ++i) {
            for (size_t j = 0; j < seq_len; ++j) {
                const_cast<double&>(head(i, j)) = x(h * d_k_ + i, j);
            }
        }
        
        heads.push_back(std::move(head));
    }
    
    return heads;
}

math::Matrix MultiHeadAttention::merge_heads(const std::vector<math::Matrix>& heads) const {
    if (heads.empty()) {
        throw std::invalid_argument("Cannot merge empty heads");
    }
    
    size_t seq_len = heads[0].cols();
    math::Matrix merged(d_model_, seq_len, 0.0);
    
    for (size_t h = 0; h < num_heads_; ++h) {
        const auto& head = heads[h];
        
        for (size_t i = 0; i < d_k_; ++i) {
            for (size_t j = 0; j < seq_len; ++j) {
                const_cast<double&>(merged(h * d_k_ + i, j)) = head(i, j);
            }
        }
    }
    
    return merged;
}

math::Matrix MultiHeadAttention::forward(const math::Matrix& x, bool use_causal_mask) {
    cached_input_ = x;
    use_causal_mask_ = use_causal_mask;
    
    cached_q_ = q_proj_->forward(x);
    cached_k_ = k_proj_->forward(x);
    cached_v_ = v_proj_->forward(x);
    cached_q_heads_ = split_heads(cached_q_);
    cached_k_heads_ = split_heads(cached_k_);
    cached_v_heads_ = split_heads(cached_v_);
    
    double scale = 1.0 / std::sqrt(static_cast<double>(d_k_));
    
    for (size_t h = 0; h < num_heads_; ++h) {
        const auto& q_head = cached_q_heads_[h];
        const auto& k_head = cached_k_heads_[h];
        const auto& v_head = cached_v_heads_[h];
        
        math::Matrix q_t = q_head.transpose();
        math::Matrix scores = matmul(q_t, k_head);
        
        for (size_t i = 0; i < scores.rows(); ++i) {
            for (size_t j = 0; j < scores.cols(); ++j) {
                const_cast<double&>(scores(i, j)) *= scale;
            }
        }
        
        if (use_causal_mask) {
            scores = apply_causal_mask(scores);
        }
        
        cached_attn_weights_heads_[h] = softmax_rows(scores);
        
        math::Matrix v_t = v_head.transpose();
        math::Matrix attn_output_T = matmul(cached_attn_weights_heads_[h], v_t);
        cached_attn_output_heads_[h] = attn_output_T.transpose();
    }
    
    math::Matrix merged_output = merge_heads(cached_attn_output_heads_);
    
    math::Matrix output = out_proj_->forward(merged_output);
    
    return output;
}

math::Matrix MultiHeadAttention::backward(const math::Matrix& grad_output) {
    math::Matrix grad_merged = out_proj_->backward(grad_output);
    
    std::vector<math::Matrix> grad_attn_output_heads = split_heads(grad_merged);
    std::vector<math::Matrix> grad_q_heads;
    std::vector<math::Matrix> grad_k_heads;
    std::vector<math::Matrix> grad_v_heads;
    
    grad_q_heads.reserve(num_heads_);
    grad_k_heads.reserve(num_heads_);
    grad_v_heads.reserve(num_heads_);
    
    double scale = 1.0 / std::sqrt(static_cast<double>(d_k_));
    
    for (size_t h = 0; h < num_heads_; ++h) {
        const auto& grad_attn_output = grad_attn_output_heads[h];
        const auto& attn_weights = cached_attn_weights_heads_[h];
        const auto& q_head = cached_q_heads_[h];
        const auto& k_head = cached_k_heads_[h];
        const auto& v_head = cached_v_heads_[h];
        
        math::Matrix grad_attn_output_T = grad_attn_output.transpose();
        
        math::Matrix v_t = v_head.transpose();
        math::Matrix grad_v_t = matmul(attn_weights.transpose(), grad_attn_output_T);
        grad_v_heads.push_back(grad_v_t.transpose());
        
        math::Matrix grad_weights = matmul(grad_attn_output_T, v_t.transpose());
        
        math::Matrix grad_scores = softmax_rows_backward(grad_weights, attn_weights);
        
        for (size_t i = 0; i < grad_scores.rows(); ++i) {
            for (size_t j = 0; j < grad_scores.cols(); ++j) {
                const_cast<double&>(grad_scores(i, j)) *= scale;
            }
        }
        
        if (use_causal_mask_) {
            for (size_t i = 0; i < grad_scores.rows(); ++i) {
                for (size_t j = 0; j < grad_scores.cols(); ++j) {
                    if (j > i) {
                        const_cast<double&>(grad_scores(i, j)) = 0.0;
                    }
                }
            }
        }
        
        math::Matrix k_t = k_head.transpose();
        math::Matrix grad_q_t = matmul(grad_scores, k_t);
        grad_q_heads.push_back(grad_q_t.transpose());
        
        math::Matrix q_t = q_head.transpose();
        math::Matrix grad_k_t = matmul(grad_scores.transpose(), q_t);
        grad_k_heads.push_back(grad_k_t.transpose());
    }
    
    math::Matrix grad_q = merge_heads(grad_q_heads);
    math::Matrix grad_k = merge_heads(grad_k_heads);
    math::Matrix grad_v = merge_heads(grad_v_heads);
    math::Matrix grad_x_q = q_proj_->backward(grad_q);
    math::Matrix grad_x_k = k_proj_->backward(grad_k);
    math::Matrix grad_x_v = v_proj_->backward(grad_v);
    
    math::Matrix grad_input(grad_x_q.rows(), grad_x_q.cols(), 0.0);
    for (size_t i = 0; i < grad_input.rows(); ++i) {
        for (size_t j = 0; j < grad_input.cols(); ++j) {
            const_cast<double&>(grad_input(i, j)) = 
                grad_x_q(i, j) + grad_x_k(i, j) + grad_x_v(i, j);
        }
    }
    
    return grad_input;
}

std::vector<Parameter*> MultiHeadAttention::parameters() {
    return {
        &q_proj_->weight(),
        &k_proj_->weight(),
        &v_proj_->weight(),
        &out_proj_->weight()
    };
}

} // namespace nn
} // namespace kaler
