// The Jekyll site published /sitemap.xml (and it's what Search Console knows).
// Keep that URL as a sitemap index pointing at @astrojs/sitemap's output.
export function GET({ site }) {
  const body = `<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><sitemap><loc>${new URL('/sitemap-0.xml', site)}</loc></sitemap></sitemapindex>`;
  return new Response(body, { headers: { 'Content-Type': 'application/xml' } });
}
