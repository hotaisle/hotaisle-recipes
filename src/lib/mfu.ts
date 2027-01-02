export const MFU_HEADER = 'Est. MFU';
export const MFU_METHOD =
	'Model FLOPs utilization estimates the share of peak compute used for prompt processing and generation. We count active experts and use dense MI300X peaks of 2,614.9 TFLOP/s for FP8 and 1,307.4 for BF16. This is not GPU busy time.';

export function formatMfu(value: number | undefined) {
	if (value === undefined) {
		return '—';
	}
	return value < 0.01 ? '<0.01%' : `${value.toFixed(2)}%`;
}
