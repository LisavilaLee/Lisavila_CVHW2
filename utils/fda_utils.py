import torch
import torch.fft

def spectral_transfer(source, target, beta=0.01):
    """
    Args:
        source: [C, H, W] tensor
        target: [C, H, W] tensor
        beta: ratio of low frequency window
    Returns:
        stylized_source: [C, H, W]
    """
    # 1. Compute FFT
    fft_src = torch.fft.fft2(source.clone(), dim=(-2, -1))
    fft_trg = torch.fft.fft2(target.clone(), dim=(-2, -1))

    # 2. Extract Amplitude and Phase
    amp_src, pha_src = torch.abs(fft_src), torch.angle(fft_src)
    amp_trg, pha_trg = torch.abs(fft_trg), torch.angle(fft_trg)

    # 3. Swap Low-Frequency Amplitude
    amp_src_shifted = torch.fft.fftshift(amp_src, dim=(-2, -1))
    amp_trg_shifted = torch.fft.fftshift(amp_trg, dim=(-2, -1))

    h, w = source.shape[-2:]
    b = int(min(h, w) * beta)
    c_h, c_w = h // 2, w // 2

    # Replace center region (low freq)
    amp_src_shifted[:, c_h-b:c_h+b, c_w-b:c_w+b] = \
        amp_trg_shifted[:, c_h-b:c_h+b, c_w-b:c_w+b]

    # Shift back
    amp_src_new = torch.fft.ifftshift(amp_src_shifted, dim=(-2, -1))

    # 4. Reconstruct Image (Inverse FFT)
    # Combine new amplitude with original source phase
    fft_src_new = amp_src_new * torch.exp(1j * pha_src)
    stylized_source = torch.fft.ifft2(fft_src_new, dim=(-2, -1)).real

    return stylized_source