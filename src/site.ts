export const origin = 'https://recipes.hotaisle.app';
export const repository = 'https://github.com/hotaisle/hotaisle-recipes';
export const consoleUrl = 'https://console.hotaisle.app/';

export function feedback(path: string) {
  const query = new URLSearchParams({
    title: `Feedback: ${path}`,
    body: `Page: ${origin}${path}\n\nWhat should change?\n\nPlease remove credentials, IP addresses, private model IDs and account information.`,
  });
  return `${repository}/issues/new?${query}`;
}
