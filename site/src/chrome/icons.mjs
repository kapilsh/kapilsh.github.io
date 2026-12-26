// SVG icon strings for the shared chrome. Plain strings (not components) so
// the identical markup can be injected into raw artifact HTML at build time.
import * as L from 'lucide-static';
import { siGithub, siX, siLinkedin } from 'simple-icons';
import { KS_MARK_PATH } from './ks-mark.mjs';

const lucide = (svg) => svg
  .replace(/\s(width|height)="24"/g, '')
  .replace(/class="[^"]*"/, 'class="ks-ico" aria-hidden="true" focusable="false"')
  .replace(/\s+/g, ' ');
const brand = (si) =>
  `<svg class="ks-ico" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" focusable="false"><path d="${si.path}"/></svg>`;

export const ICONS = {
  home: lucide(L.House), categories: lucide(L.FolderTree), tags: lucide(L.Tags), archives: lucide(L.Archive),
  mxfp4: lucide(L.Calculator), rope: lucide(L.Compass), about: lucide(L.CircleUser),
  shardlock: lucide(L.Layers), perfessor: lucide(L.Gauge), cuda: lucide(L.Cpu), nano: lucide(L.Network),
  memory: lucide(L.MemoryStick), flask: lucide(L.FlaskConical),
  sun: lucide(L.Sun), moon: lucide(L.Moon), monitor: lucide(L.Monitor), search: lucide(L.Search),
  menu: lucide(L.Menu), close: lucide(L.X), chevron: lucide(L.ChevronRight), up: lucide(L.ArrowUp),
  calendar: lucide(L.CalendarDays), folder: lucide(L.Folder), pin: lucide(L.Pin), clock: lucide(L.Clock3),
  rss: lucide(L.Rss), link: lucide(L.Link), copy: lucide(L.Copy), check: lucide(L.Check), tag: lucide(L.Tag),
  left: lucide(L.ArrowLeft), right: lucide(L.ArrowRight), external: lucide(L.ArrowUpRight),
  panelClose: lucide(L.PanelRightClose), panelOpen: lucide(L.PanelRightOpen),
  github: brand(siGithub), x: brand(siX), linkedin: brand(siLinkedin),
};

// <symbol> sprite, emitted once per page; reference with ksMark().
export const SPRITE =
  `<svg xmlns="http://www.w3.org/2000/svg" style="display:none" aria-hidden="true">` +
  `<symbol id="ks-mark" viewBox="0 0 128 128"><path fill-rule="evenodd" fill="#76b900" d="${KS_MARK_PATH}"/></symbol></svg>`;
export const ksMark = (cls = 'ks-ico') => `<svg class="${cls}" aria-hidden="true" focusable="false"><use href="#ks-mark"></use></svg>`;
