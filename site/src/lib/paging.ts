import { homePosts } from './posts';
export const PER_PAGE = 10; // Chirpy's `paginate: 10` — keeps /page2/ … /page4/ stable
export async function page(n: number) {
  const all = await homePosts();
  return { posts: all.slice((n - 1) * PER_PAGE, n * PER_PAGE), pages: Math.ceil(all.length / PER_PAGE) };
}
