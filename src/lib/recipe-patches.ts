const PROJECTS = new Map([
	['vLLM', 'vllm-project/vllm'],
	['SGLang', 'sgl-project/sglang'],
	['AITER', 'ROCm/aiter'],
]);
const REFERENCE =
	/\bAITER [^()·]+ \(#(?<aiter>\d+)\)|(?:(?:(?<name>vLLM|SGLang|AITER) )?PRs? )?#(?<pr>\d+)/gu;

export function pullRequestUrl(project: string, pr: number) {
	return `https://github.com/${project}/pull/${pr}`;
}

// A patch can belong to a library other than the inference engine. Older records
// sometimes name that library only in the setting, e.g. “AITER fused MoE: PR #9383”.
export function patchText<T>(
	text: string,
	link: (label: string, href: string) => T,
	field = ''
): (string | T)[] {
	if (!text.includes('#')) {
		return [text];
	}
	const parts: (string | T)[] = [];
	let offset = 0;
	for (const match of text.matchAll(REFERENCE)) {
		const { name, pr, aiter } = match.groups ?? {};
		const project = aiter
			? PROJECTS.get('AITER')
			: (PROJECTS.get(name ?? field.split(' ', 1)[0]) ?? PROJECTS.get(text.split(' ', 1)[0]));
		if (!project) {
			continue;
		}
		if (offset < match.index) {
			parts.push(text.slice(offset, match.index));
		}
		parts.push(link(match[0], pullRequestUrl(project, Number(pr ?? aiter))));
		offset = match.index + match[0].length;
	}
	if (offset < text.length) {
		parts.push(text.slice(offset));
	}
	return parts;
}
