import study from '@/data/recipes/qwen38-study.json';

export function GET() {
	return Response.json(study);
}
