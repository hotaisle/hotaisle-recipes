import { historyBody } from '@/training.ts';

export function GET() {
  return new Response(historyBody, { headers: { 'Content-Type': 'application/json' } });
}
