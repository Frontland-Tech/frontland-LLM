pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn softplus(x: f32) -> f32 {
    // Written so that a large x does not overflow.
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

/// Scales `x` to a mean square of one, then by `weight`.
pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let scale = 1.0 / (fl_tensor::dot(x, x) / x.len() as f32 + eps).sqrt();
    x.iter_mut().zip(weight).for_each(|(x, w)| *x = *x * scale * w);
}

/// Scales `x` to length one.
pub fn unit(x: &mut [f32], eps: f32) {
    let scale = 1.0 / (fl_tensor::dot(x, x) + eps).sqrt();
    x.iter_mut().for_each(|x| *x *= scale);
}
