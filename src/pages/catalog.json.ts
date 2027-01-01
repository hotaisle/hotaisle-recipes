import { recipeIndex } from '@/recipe-index.ts';

export async function GET() {
  return Response.json(await recipeIndex());
}
