import { manifestBody } from '@/training.ts';

export function GET() {
  return new Response(manifestBody, { headers: { 'Content-Type': 'application/json' } });
}
