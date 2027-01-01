import { modelSearchText } from '@/lib/fit-search.ts';

const slug = 'trellis-3';

export const trellis = {
	slug,
	path: `/models/${slug}`,
	name: 'TRELLIS.3',
	publisher: 'Microsoft',
	status: 'No public weights',
	description:
		'Microsoft’s TRELLIS.3 generates 3D meshes from text or reference images. Microsoft hasn’t released the model weights, so we can’t test it on AMD MI300X yet.',
	source: 'https://github.com/microsoft/TRELLIS.3',
	gallery: 'https://microsoft.github.io/TRELLIS.3/#gallery',
};

export const trellisSearch = {
	gpu: null,
	engine: null,
	nodes: 0,
	status: trellis.status,
	href: trellis.path,
	text: modelSearchText(
		`${trellis.publisher}/${trellis.name} 3D mesh text to 3D image to 3D ${trellis.status}`
	),
};
