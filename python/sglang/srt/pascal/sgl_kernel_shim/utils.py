"""``sgl_kernel.utils`` subset for Pascal."""


def is_arch_support_pdl() -> bool:
    # Programmatic dependent launch needs sm_90.
    return False
