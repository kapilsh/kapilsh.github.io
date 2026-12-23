/* NCCL Internals - 8: Hierarchical Collectives
 * Figures, calculators and puzzles for _posts/2027-01-11-nccl-internals-8-hierarchical-collectives.md.
 * Each block below fills one container of the post. */
(function () {
  'use strict';

  var $ = function (i) {
    return document.getElementById(i);
  };

  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
  }
  function out(el, items) {
    el.innerHTML = items
      .map(function (o) {
        return (
          '<div class="o ' +
          (o[3] || '') +
          '"><span class="k">' +
          o[0] +
          '</span><span class="v">' +
          o[1] +
          '</span><span class="r">' +
          o[2] +
          '</span></div>'
        );
      })
      .join('');
  }
  function seg(el, opts, cur, cb) {
    el.className = 'chips';
    opts.forEach(function (o) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip';
      b.textContent = o[0];
      b.setAttribute('aria-pressed', String(o[1] === cur));
      b.onclick = function () {
        [].forEach.call(el.children, function (c) {
          c.setAttribute('aria-pressed', 'false');
        });
        b.setAttribute('aria-pressed', 'true');
        cb(o[1]);
      };
      el.appendChild(b);
    });
  }
  function bytes(b) {
    var u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'],
      i = 0;
    while (b >= 1024 && i < 4) {
      b /= 1024;
      i++;
    }
    return (b >= 100 || b === Math.round(b) ? Math.round(b) : b.toFixed(1)) + ' ' + u[i];
  }

  /* nav position */

  var col = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)'];
  var RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
  function ease(t) {
    return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  }
  function pop(k) {
    var n = 0;
    while (k) {
      n += k & 1;
      k >>= 1;
    }
    return n;
  }

  /* player: one clock and one button for each figure */
  function player(fig, dur, draw, still) {
    var btn = fig.querySelector('.pbtn'),
      on = !RM,
      vis = false,
      t = RM ? still : 0,
      last = 0,
      raf = 0;
    function label() {
      btn.innerHTML = on
        ? '<span aria-hidden="true">❚❚</span> Pause'
        : '<span aria-hidden="true">▶</span> Play';
    }
    function tick(n) {
      raf = 0;
      if (!on || !vis) return;
      if (last) t = (t + Math.min(n - last, 100)) % dur;
      last = n;
      draw(t);
      raf = requestAnimationFrame(tick);
    }
    function go() {
      if (on && vis && !raf) {
        last = 0;
        raf = requestAnimationFrame(tick);
      }
    }
    btn.onclick = function () {
      on = !on;
      label();
      go();
    };
    label();
    draw(t);
    if ('IntersectionObserver' in window)
      new IntersectionObserver(
        function (e) {
          vis = e[e.length - 1].isIntersecting;
          go();
        },
        { rootMargin: '80px' },
      ).observe(fig);
    else {
      vis = true;
      go();
    }
    return {
      pause: function () {
        if (on) {
          on = false;
          label();
        }
      },
      set: function (x) {
        t = x;
      },
    };
  }

  function along(p, f) {
    var L = [0],
      i;
    for (i = 1; i < p.length; i++) L[i] = L[i - 1] + Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]);
    var d = f * L[L.length - 1];
    for (i = 1; i < p.length - 1 && L[i] < d; i++);
    var g = L[i] - L[i - 1] ? (d - L[i - 1]) / (L[i] - L[i - 1]) : 1;
    return [p[i - 1][0] + (p[i][0] - p[i - 1][0]) * g, p[i - 1][1] + (p[i][1] - p[i - 1][1]) * g];
  }
  function R(x, y, w, h, c, r) {
    return (
      '<rect x="' +
      x +
      '" y="' +
      y +
      '" width="' +
      w +
      '" height="' +
      h +
      '" rx="' +
      (r == null ? 6 : r) +
      '" class="' +
      c +
      '"/>'
    );
  }
  function X(x, y, t, c, a) {
    return (
      '<text x="' +
      x +
      '" y="' +
      y +
      '" class="' +
      (c || 'ti') +
      '"' +
      (a ? ' text-anchor="' + a + '"' : '') +
      '>' +
      esc(t) +
      '</text>'
    );
  }
  function M(x, y, t, c) {
    return X(x, y, t, c, 'middle');
  }
  function PL(p, c, m) {
    return (
      '<path d="M' +
      p
        .map(function (q) {
          return q.join(',');
        })
        .join(' L') +
      '" class="' +
      c +
      '"' +
      (m ? ' marker-end="url(#' + m + ')"' : '') +
      '/>'
    );
  }
  function tk(p, c, s) {
    s = s || 18;
    return (
      '<rect x="' +
      (p[0] - s / 2).toFixed(1) +
      '" y="' +
      (p[1] - s / 2).toFixed(1) +
      '" width="' +
      s +
      '" height="' +
      s +
      '" rx="4" class="' +
      c +
      '" style="stroke:var(--ink);stroke-width:1.2"/>'
    );
  }
  function cl(x) {
    return Math.max(0, Math.min(1, x));
  }

  /* sequence diagrams */
  function seq(id, get, tog) {
    var f = $(id),
      svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      T = 1700,
      cur = 0,
      was = '',
      D = get;
    function draw(t) {
      var d = D[cur],
        n = d.m.length,
        k = Math.min(n - 1, Math.floor(t / T)),
        u = cl((t - k * T) / (T - 600)),
        h = '',
        L = d.l.length,
        w = 832 / L,
        H = +svg.getAttribute('viewBox').split(' ')[3],
        dy = (H - 74) / Math.max(n, d.min || 0);
      if (t >= n * T) {
        k = n - 1;
        u = 1;
      }
      function cx(i) {
        return 14 + w * i + w / 2;
      }
      d.l.forEach(function (l, i) {
        h +=
          PL(
            [
              [cx(i), 44],
              [cx(i), H - 8],
            ],
            'life',
          ) +
          R(14 + w * i + 4, 6, w - 8, 38, l[2]) +
          M(cx(i), 22, l[0], 'tb') +
          M(cx(i), 37, l[1], 'ts');
      });
      d.m.forEach(function (m, i) {
        if (i > k) return;
        var y = 72 + i * dy,
          a = cx(m[0]),
          b = cx(m[1]),
          on = i === k,
          v = on ? ease(u) : 1,
          c = m[2];
        if (a === b) {
          var tw = m[3].length * 6.7 + 16,
            x = Math.max(14, Math.min(846 - tw, a - tw / 2));
          h +=
            R(x.toFixed(1), y - 13, tw.toFixed(1), 24, c === 2 ? 'cpb' : on ? 'acc' : 'bx', 5) +
            M(x + tw / 2, y + 3.5, m[3], 'ti');
        } else {
          var e = a + (b - a) * v,
            dir = b > a ? -1 : 1;
          h += PL(
            [
              [a, y + 8],
              [(i < k || u >= 1 ? b + dir * 1 : e).toFixed(1), y + 8],
            ],
            'e ' + (c ? 'c' : 'a') + (m[5] ? ' dashx' : ''),
            i < k || u >= 1 ? (c ? 'arc' : 'ara') : '',
          );
          var tw2 = m[3].length * 6.7 + 10,
            mx = Math.max(14 + tw2 / 2, Math.min(846 - tw2 / 2, (a + b) / 2));
          h +=
            '<rect x="' +
            (mx - tw2 / 2).toFixed(1) +
            '" y="' +
            (y - 13) +
            '" width="' +
            tw2.toFixed(1) +
            '" height="16" style="fill:var(--paper)" opacity=".92"/>' +
            M(mx, y - 1, m[3], 'ti');
          if (on && u < 1) h += tk([e, y + 8], c ? 'pf' : 'pd', 14);
        }
      });
      svg.innerHTML = h;
      var s = cur + '.' + k;
      if (s !== was) {
        was = s;
        cap.innerHTML = '<b>' + (k + 1) + '.</b> ' + d.m[k][4];
      }
    }
    var pl = player(
      f,
      1e9,
      function (t) {
        draw(t % (D[cur].m.length * T + 1800));
      },
      T * 99,
    );
    if (RM) draw(D[cur].m.length * T);
    if (tog)
      seg(
        $(id + 'B'),
        D.map(function (d, i) {
          return [d.n, i];
        }),
        0,
        function (v) {
          cur = v;
          was = '';
          pl.set(RM ? D[v].m.length * T : 0);
          draw(RM ? D[v].m.length * T : 0);
        },
      );
  }

  /* figure: hierarchical AllReduce with values */
  (function () {
    var f = $('tier'),
      svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      T = 3000,
      was = -1,
      C = [
        '<b>Start.</b> Each GPU has four blocks. All blocks of one GPU have the same value.',
        '<b>Phase 1, up.</b> NVLink brings block k of all four GPUs to GPU k. The sums are 10 and 26.',
        '<b>Phase 2, across.</b> Each GPU exchanges its node sum with the same GPU of the other node: 10 + 26 = 36.',
        '<b>Phase 3, down.</b> Each GPU sends its final block to the other GPUs of its node.',
        '<b>End.</b> All GPUs have 36 in all blocks.',
      ];
    function gx(n, g) {
      return 26 + n * 430 + g * 96;
    }
    function ry(b) {
      return 92 + b * 54;
    }
    player(
      f,
      T * 5,
      function (t) {
        var s = Math.floor(t / T) % 5,
          u = cl((t - s * T) / (T - 900)),
          h = '',
          tok = '',
          n,
          g,
          b,
          v,
          cls,
          e = ease(u);
        if (s !== was) {
          was = s;
          cap.innerHTML = C[s];
        }
        for (n = 0; n < 2; n++) {
          h +=
            R(14 + n * 430, 38, 402, 272, 'frame', 8) +
            X(26 + n * 430, 57, 'Node ' + n, 'tb') +
            X(404 + n * 430, 57, s === 1 || s === 3 ? 'NVLink is active' : '', 'ts', 'end');
          for (g = 0; g < 4; g++) {
            h += M(gx(n, g) + 43, 80, 'GPU ' + (n * 4 + g), 'ti');
            for (b = 0; b < 4; b++) {
              var own = b === g,
                base = n * 4 + g + 1,
                sum = n ? 26 : 10;
              v = base;
              cls = 'cell';
              if (s === 1) {
                if (own && u >= 1) {
                  v = sum;
                  cls = 'part2';
                } else if (!own && u > 0.05) cls = 'gone';
              }
              if (s === 2) {
                if (own) {
                  v = u >= 1 ? 36 : sum;
                  cls = u >= 1 ? 'full2' : 'part2';
                } else cls = 'gone';
              }
              if (s === 3) {
                if (own || u >= 1) {
                  v = 36;
                  cls = 'full2';
                } else cls = 'gone';
              }
              if (s === 4) {
                v = 36;
                cls = 'full2';
              }
              h +=
                R(gx(n, g), ry(b), 86, 44, cls, 5) +
                (cls === 'gone' ? '' : M(gx(n, g) + 43, ry(b) + 27, String(v), 'cv'));
              function mv(x0, x1, txt, c2) {
                var x = x0 + (x1 - x0) * e;
                tok +=
                  R(x.toFixed(1), ry(b) + 7, 86, 30, c2, 5).replace(
                    '/>',
                    ' style="stroke:var(--ink);stroke-width:1.3"/>',
                  ) + M(x + 43, ry(b) + 27, txt, 'cv');
              }
              if (u < 1) {
                if (s === 1 && !own) mv(gx(n, g), gx(n, b), String(base), 'cell');
                if (s === 3 && !own) mv(gx(n, b), gx(n, g), '36', 'full2');
              }
              if (s === 2 && own && u < 1) mv(gx(n, g), gx(1 - n, g), String(sum), 'part2');
            }
          }
        }
        h += tok;
        ['Start', '1 Up: ReduceScatter', '2 Across: AllReduce', '3 Down: AllGather', 'End'].forEach(
          function (x, i) {
            h +=
              R(14 + i * 167, 326, 160, 28, i === s ? 'acc' : i < s ? 'cl' : 'bx2', 5) +
              M(94 + i * 167, 344, x, i === s ? 'tb' : 'ts');
          },
        );
        h +=
          X(
            14,
            380,
            s === 2
              ? 'Network: 4 rails at the same time. Each NIC sends one block, not four.'
              : s === 1 || s === 3
                ? 'Network: idle in this phase. A pipeline can remove this idle time.'
                : '',
            'ts',
          ) + X(430, 22, s === 2 ? '4 rails' : '', 'tb', 'middle');
        svg.innerHTML = h;
      },
      T * 2.5,
    );
  })();

  /* figure: order of work */
  (function () {
    var f = $('lane'),
      svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      cur = 0,
      was = '',
      pl,
      X0 = 150,
      W = 690;
    var LN = ['NVLink', 'GPU', 'Control', 'NIC'],
      D = [
        [
          'A. NVLSTree + CPU proxy',
          5,
          'CPU thread',
          [
            [0, 1, 0, 'Switch adds', 'The switch adds the data of the node'],
            [2, 0.35, 1, 'Post', 'The proxy finds the tail and posts the send'],
            [3, 1, 0, 'To root', 'The chunk goes to the root node'],
            [2, 0.35, 1, 'Flush, tail', 'The proxy of the root flushes and advances the tail'],
            [1, 0.5, 2, 'Add', 'The kernel of the root adds the two node sums'],
            [2, 0.35, 1, 'Post', 'The proxy of the root posts the result'],
            [3, 1, 0, 'Return', 'The result goes back to the other node'],
            [2, 0.35, 1, 'Flush, tail', 'The proxy flushes and advances the tail'],
            [0, 1, 0, 'Multicast', 'The switch copies the result to all GPUs'],
          ],
        ],
        [
          'B1. Rail ReduceScatter + GIN',
          5,
          'GPU warp',
          [
            [0, 1, 0, 'Reduce', 'The worker warps reduce a block over the node'],
            [2, 0.2, 1, 'Put', 'The network warp posts the put'],
            [3, 1, 0, 'To rail peer', 'The block goes to its owner on the rail'],
            [2, 0.2, 1, 'Signal', 'The network warp sees the signal'],
            [1, 0.5, 2, 'Add', 'The workers add the block from the inbox'],
          ],
        ],
        [
          'B2. Rail AllGather + GIN',
          6,
          'GPU warp',
          [
            [2, 0.2, 1, 'Put', 'The network warp posts the put to the next node'],
            [3, 1, 0, 'Ring hop', 'The chunk goes to the next node'],
            [2, 0.2, 1, 'Signal', 'The NIC writes the signal, and all warps see it'],
            [0, 1, 0, 'Multicast', 'The other warps copy the chunk to the node'],
          ],
        ],
        [
          'C. Copy engine + RMA',
          6,
          'CPU thread',
          [
            [2, 0.35, 1, 'Post', 'The RMA thread posts the put. One stream operation started all puts'],
            [3, 1, 0, 'To rail peer', 'The chunk goes to the same GPU of the other node'],
            [1, 0.2, 1, 'Stream waits', 'The stream waits for the signal of the NIC'],
            [0, 1, 0, 'Copy engine', 'A copy engine sends the chunk to the GPUs of the node'],
          ],
        ],
        [
          'D. MSCCL++ plan',
          1,
          'CPU thread',
          [
            [0, 1, 0, 'Packets up', 'Each GPU sends packets to the owner of each slice'],
            [1, 0.6, 2, 'Add', 'The owner polls the flags and adds the packets'],
            [2, 0.35, 1, 'Post', 'The proxy service posts the put'],
            [3, 1.6, 0, 'Exchange', 'The slice goes to all other nodes, with flags in the packets'],
            [1, 0.6, 2, 'Add', 'The owner polls the flags and adds the remote packets'],
            [0, 1, 0, 'Packets down', 'The owner sends the final slice to each GPU'],
            [1, 0.5, 2, 'Unpack', 'Each GPU removes the flags'],
          ],
        ],
      ].map(function (d) {
        var iv = [[], [], [], []],
          ev = [],
          c,
          k,
          end = 0;
        for (c = 0; c < d[1]; c++) {
          var t = 0;
          d[3].forEach(function (o, k) {
            var a = iv[o[0]].slice().sort(function (p, q) {
                return p[0] - q[0];
              }),
              s = t;
            a.forEach(function (p) {
              if (s < p[1] - 1e-9 && s + o[1] > p[0] + 1e-9) s = p[1];
            });
            iv[o[0]].push([s, s + o[1]]);
            t = s + o[1];
            ev.push([c, k, s, t]);
            end = Math.max(end, t);
          });
        }
        return { n: d[0], c: d[1], w: d[2], o: d[3], e: ev, end: end };
      });
    var C = ['pd', 'pf', 'pc'];
    function draw(t) {
      var d = D[cur],
        u = t / 620,
        h = '',
        S = W / d.end,
        act = {},
        tx = [];
      LN.forEach(function (l, i) {
        var y = 14 + i * 52;
        h +=
          X(14, y + 18, l, 'tb') +
          X(14, y + 34, ['inside the node', 'add or wait', d.w, 'between nodes'][i], 'ts') +
          R(X0, y, W, 42, 'cell', 5);
      });
      d.e.forEach(function (e) {
        var o = d.o[e[1]],
          x = X0 + e[2] * S,
          w = (e[3] - e[2]) * S,
          v = cl((u - e[2]) / (e[3] - e[2])),
          y = 14 + o[0] * 52;
        if (v <= 0) return;
        if (v < 1) {
          act[e[1]] = 1;
          tx.push([e[0], o[4]]);
        }
        h +=
          '<rect x="' +
          (x + 1).toFixed(1) +
          '" y="' +
          (y + 3) +
          '" width="' +
          Math.max(1, (w - 2) * v).toFixed(1) +
          '" height="36" rx="3" class="' +
          C[o[2]] +
          '"' +
          (v < 1 ? ' style="stroke:var(--ink);stroke-width:1.5"' : '') +
          '/>' +
          (w > 11 ? M(x + w / 2, y + 26, String(e[0]), 'lnn') : '');
      });
      if (u < d.end)
        h += PL(
          [
            [X0 + u * S, 8],
            [X0 + u * S, 226],
          ],
          'e',
        );
      var n = d.o.length,
        w = 832 / n;
      h += X(14, 252, 'The steps of one chunk', 'ts');
      d.o.forEach(function (o, k) {
        h +=
          R((14 + k * w).toFixed(1), 262, (w - 5).toFixed(1), 44, act[k] ? 'acc' : 'bx2', 5) +
          '<rect x="' +
          (14 + k * w + 5).toFixed(1) +
          '" y="268" width="9" height="9" rx="2" class="' +
          C[o[2]] +
          '"/>' +
          M(14 + k * w + (w - 5) / 2 + (n > 7 ? 3 : 0), 276, LN[o[0]], 'ts') +
          M(14 + k * w + (w - 5) / 2, 295, o[3], 'ti');
      });
      var nic = 0,
        nv = 0;
      d.e.forEach(function (e) {
        var q = cl((u - e[2]) / (e[3] - e[2])) * (e[3] - e[2]);
        if (d.o[e[1]][0] === 3) nic += q;
        if (d.o[e[1]][0] === 0) nv += q;
      });
      var el = Math.min(Math.max(u, 0.01), d.end);
      h += X(
        14,
        338,
        'Busy until now:  NVLink ' +
          Math.round((100 * nv) / el) +
          '%   NIC ' +
          Math.round((100 * nic) / el) +
          '%',
        'ti',
      );
      svg.innerHTML = h;
      var key =
        cur +
        ':' +
        tx
          .map(function (x) {
            return x.join();
          })
          .join('|');
      if (key !== was) {
        was = key;
        cap.innerHTML =
          '<b>' +
          (u >= d.end
            ? 'End.'
            : 'At the same time: ' + tx.length + (tx.length === 1 ? ' operation.' : ' operations.')) +
          '</b> ' +
          (tx.length
            ? 'Chunk ' + tx[0][0] + ': ' + tx[0][1] + '.'
            : d.c === 1
              ? 'This plan sends the full message in one pass.'
              : 'All ' + d.c + ' chunks are complete.');
      }
    }
    pl = player(
      f,
      1e9,
      function (t) {
        draw(t % (D[cur].end * 620 + 2600));
      },
      D[0].end * 310,
    );
    seg(
      $('laneB'),
      D.map(function (d, i) {
        return [d.n, i];
      }),
      0,
      function (v) {
        cur = v;
        was = '';
        pl.set(RM ? D[v].end * 310 : 0);
        draw(RM ? D[v].end * 310 : 0);
      },
    );
  })();

  /* tier calculator */
  (function () {
    var s = { g: 8, b: 50, m: 0, c: 512 };
    function us(x) {
      return x >= 1e6
        ? (x / 1e6).toFixed(2) + ' s'
        : x >= 1e3
          ? (x / 1e3).toFixed(2) + ' ms'
          : x >= 10
            ? Math.round(x) + ' µs'
            : x.toFixed(1) + ' µs';
    }
    function go() {
      var S = Math.pow(2, +$('hS').value),
        N = Math.pow(2, +$('hN').value),
        U = +$('hU').value,
        L = +$('hL').value,
        sl = S / s.g,
        up = s.m ? S + sl : (2 * S * (s.g - 1)) / s.g,
        nb = (2 * sl * (N - 1)) / N,
        c = Math.min(s.c * 1024, sl),
        tu = up / U / 1e3,
        tn = nb / s.b / 1e3,
        first = 2 * (L + c / s.b / 1e3) + (2 * c) / U / 1e3,
        seq = tu + tn + 2 * L,
        pipe = Math.min(seq, Math.max(tu, tn) + first),
        mx = seq;
      $('hSv').textContent = bytes(S);
      $('hNv').textContent = N + ' nodes, ' + N * s.g + ' GPUs';
      $('hUv').textContent = U + ' GB/s';
      $('hLv').textContent = L + ' µs';
      function bar(n, p, v) {
        return (
          '<div class="mr"><span class="mn">' +
          n +
          '</span><span class="mb hb">' +
          p
            .map(function (q) {
              return (
                '<i style="width:' + Math.max(0.6, (q[0] / mx) * 100) + '%;background:' + q[1] + '"></i>'
              );
            })
            .join('') +
          '</span><span class="mv">' +
          us(v) +
          '</span></div>'
        );
      }
      $('hBars').innerHTML =
        bar('NVLink work', [[tu, 'var(--s1)']], tu) +
        bar('Network work', [[tn, 'var(--s2)']], tn) +
        bar(
          'One phase at a time',
          [
            [tu, 'var(--s1)'],
            [tn, 'var(--s2)'],
            [2 * L, 'var(--mute)'],
          ],
          seq,
        ) +
        bar('With a pipeline', [[pipe, 'var(--s4)']], pipe);
      var ps = (s.b * 1e9) / c;
      out($('hOut'), [
        ['Bytes on NVLink, each GPU', bytes(up), s.m ? 'S + S / g' : '2 × S × (g − 1) / g'],
        ['Bytes on each NIC', bytes(nb), '2 × (S / g) × (N − 1) / N'],
        [
          'Messages to fill the NIC',
          ps >= 1e6 ? (ps / 1e6).toFixed(1) + ' M/s' : Math.round(ps / 1e3) + ' k/s',
          'for chunks of ' + bytes(c),
        ],
        ['Speed-up of the pipeline', (seq / pipe).toFixed(2) + '×', 'the maximum is 2×'],
      ]);
      var w =
        tu > tn * 1.05
          ? 'NVLink sets the time. A faster NIC does not help. ' + (s.m ? '' : 'Try the switch.')
          : tn > tu * 1.05
            ? 'The network sets the time. More NVLink bandwidth does not help.'
            : 'The two tiers have almost the same time. This is a balanced system.';
      var e = $('hTxt');
      e.className = 'simout ' + (c === sl && sl < s.c * 1024 ? 'warn' : 'ok');
      e.innerHTML =
        '<b>' +
        w +
        '</b> ' +
        (sl <= s.c * 1024
          ? 'The slice of one GPU is only one chunk, so a pipeline has no effect. The handoff time is important here.'
          : 'Each GPU sends its slice of ' + bytes(sl) + ' in ' + Math.ceil(sl / c) + ' chunks.');
    }
    seg(
      $('hG'),
      [
        ['4', 4],
        ['8', 8],
        ['72', 72],
      ],
      8,
      function (v) {
        s.g = v;
        go();
      },
    );
    seg(
      $('hB'),
      [
        ['200 Gb/s', 25],
        ['400 Gb/s', 50],
        ['800 Gb/s', 100],
      ],
      50,
      function (v) {
        s.b = v;
        go();
      },
    );
    seg(
      $('hM'),
      [
        ['GPU to GPU', 0],
        ['NVSwitch adds and copies', 1],
      ],
      0,
      function (v) {
        s.m = v;
        go();
      },
    );
    seg(
      $('hC'),
      [
        ['64 KiB', 64],
        ['512 KiB', 512],
        ['4 MiB', 4096],
      ],
      512,
      function (v) {
        s.c = v;
        go();
      },
    );
    ['hS', 'hN', 'hU', 'hL'].forEach(function (i) {
      $(i).oninput = go;
    });
    go();
  })();

  /* Schedules. Each one is a list of steps on a small model of the buffers. A mask holds the set of ranks that contributed. */
  var SC = (function () {
    function Sim(o) {
      o.st = [];
      for (var r = 0; r < o.R; r++) {
        o.st[r] = [];
        for (var b = 0; b < o.B; b++) o.st[r][b] = o.init(r, b);
      }
      o.states = [copy(o.st)];
      o.steps = [];
      o.step = function (c, f) {
        var pre = copy(o.st),
          m = [],
          w = [];
        var put = function (r, b, k, op) {
          w.push([r, b, k, op]);
        };
        var A = {
          send: function (a, z, b, op, via, keep) {
            var k = pre[a][b];
            if (!k) throw Error(o.id + ': empty send ' + a + '>' + z + ' b' + b);
            m.push({ a: [a, b], z: [z, b], k: k, via: via, t0: 0, t1: 1 });
            put(z, b, k, op);
            if (op === 'add' && !keep) put(a, b, 0, 'clr');
          },
          xfer: function (a, ba, z, bz, via) {
            var k = pre[a][ba];
            if (!k) throw Error(o.id + ': empty xfer');
            m.push({ a: [a, ba], z: [z, bz], k: k, via: via, t0: 0, t1: 1 });
            put(z, bz, k, 'set');
          },
          local: function (r, b1, b2) {
            var k = pre[r][b1];
            m.push({ a: [r, b1], z: [r, b2], k: k, t0: 0, t1: 1 });
            put(r, b2, k, 'add');
          },
          gather: function (src, b, p, z, keep) {
            var k = 0;
            src.forEach(function (s) {
              if (k & pre[s][b]) throw Error('overlap');
              k |= pre[s][b];
              m.push({ a: [s, b], p: p, k: pre[s][b], t0: 0, t1: 0.5 });
              if (s !== z && !keep) put(s, b, 0, 'clr');
            });
            (Array.isArray(z) ? z : [z]).forEach(function (q) {
              m.push({ p0: p, z: [q, b], k: k, t0: 0.5, t1: 1 });
              put(q, b, k, 'set');
            });
          },
          cast: function (s, b, p, zs) {
            var k = pre[s][b];
            if (!k) throw Error(o.id + ': empty cast');
            m.push({ a: [s, b], p: p, k: k, t0: 0, t1: 0.5 });
            zs.forEach(function (z) {
              m.push({ p0: p, z: [z, b], k: k, t0: 0.5, t1: 1 });
              put(z, b, k, 'set');
            });
          },
        };
        f(A, pre);
        w.filter(function (x) {
          return x[3] === 'clr';
        }).forEach(function (x) {
          o.st[x[0]][x[1]] = 0;
        });
        w.forEach(function (x) {
          if (x[3] === 'set') o.st[x[0]][x[1]] = x[2];
          if (x[3] === 'add') {
            if (o.st[x[0]][x[1]] & x[2]) throw Error(o.id + ': counted twice r' + x[0] + ' b' + x[1]);
            o.st[x[0]][x[1]] |= x[2];
          }
        });
        o.steps.push({ c: c, m: m });
        o.states.push(copy(o.st));
      };
      return o;
    }
    function copy(s) {
      return s.map(function (r) {
        return r.slice();
      });
    }
    function each(n, f) {
      for (var i = 0; i < n; i++) f(i);
    }

    var rl = [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
      ],
      ml = rl.concat([
        [0, 2],
        [1, 3],
      ]);

    var all = function (R) {
        return function () {
          return (1 << R) - 1;
        };
      },
      own = function (r) {
        return 1 << r;
      };
    var S = {};

    var P2 = [
        [40, 150],
        [220, 150],
        [460, 150],
        [640, 150],
      ],
      F2 = [
        { x: 22, y: 20, w: 374, h: 212, t: 'Node 0' },
        { x: 442, y: 20, w: 374, h: 212, t: 'Node 1' },
      ];
    var net = function (t) {
      return { x: 22, y: 266, w: 794, h: 36, t: t, net: 1 };
    };
    var H2 = [
      { x: 40, y: 56, w: 338, h: 34, t: 'NVSwitch' },
      { x: 460, y: 56, w: 338, h: 34, t: 'NVSwitch' },
    ];
    S.arNvlsTree = function () {
      var o = Sim({
        id: 'arNvlsTree',
        R: 4,
        B: 2,
        heads: ['A', 'B'],
        init: own,
        goal: all(4),
        pos: P2,
        frames: F2,
        hubs: H2.concat([net('Network')]),
        H: 316,
        vl: 1,
        vn: 1,
        bw: 140,
      });
      var h = function (n, b) {
        return [P2[2 * n + b][0] + 70, 73];
      };
      o.step(
        'In each node, the switch adds the data. Head GPU 0 gets half A. Head GPU 1 gets half B.',
        function (A) {
          each(2, function (n) {
            each(2, function (b) {
              A.gather([2 * n, 2 * n + 1], b, h(n, b), 2 * n + b);
            });
          });
        },
      );
      o.step(
        'Up. The heads send the node sums to the root of their tree. Each half has a different root node.',
        function (A) {
          A.send(2, 0, 0, 'add', { net: 1 });
          A.send(1, 3, 1, 'add', { net: 1 });
        },
      );
      o.step('Down. Each root sends the complete half to the other node.', function (A) {
        A.send(0, 2, 0, 'set', { net: 1 });
        A.send(3, 1, 1, 'set', { net: 1 });
      });
      o.step('Each head writes one time. The switch copies the half to all GPUs in the node.', function (A) {
        each(2, function (n) {
          each(2, function (b) {
            A.cast(2 * n + b, b, h(n, b), [2 * n, 2 * n + 1]);
          });
        });
      });
      return o;
    };
    S.arColl = function () {
      var o = Sim({
        id: 'arColl',
        R: 4,
        B: 2,
        heads: ['A', 'B'],
        init: own,
        goal: all(4),
        pos: P2.map(function (p) {
          return [p[0], 96];
        }),
        frames: F2,
        hubs: [net('Network switch that can add (SHARP)')],
        H: 316,
        vn: 1,
        bw: 140,
        pl: [
          [0, 1],
          [2, 3],
        ],
      });
      o.step('In each node, the GPUs send their data to the head GPU of each half.', function (A) {
        each(2, function (n) {
          A.send(2 * n + 1, 2 * n, 0, 'add');
          A.send(2 * n, 2 * n + 1, 1, 'add');
        });
      });
      o.step(
        'The heads send to the network switch. The switch adds the data of all nodes and returns the result.',
        function (A) {
          A.gather([0, 2], 0, [330, 284], [0, 2]);
          A.gather([1, 3], 1, [530, 284], [1, 3]);
        },
      );
      o.step('The heads copy the complete halves to the other GPUs in the node.', function (A) {
        each(2, function (n) {
          A.send(2 * n, 2 * n + 1, 0, 'set');
          A.send(2 * n + 1, 2 * n, 1, 'set');
        });
      });
      return o;
    };

    var P3 = [],
      F3 = [],
      H3 = [];
    each(3, function (n) {
      F3.push({ x: 6 + n * 285, y: 20, w: 278, h: 206, t: 'Node ' + n });
      H3.push({ x: 16 + n * 285, y: 52, w: 258, h: 32, t: 'NVSwitch' });
      each(2, function (l) {
        P3.push([16 + n * 285 + l * 132, 142]);
      });
    });
    var net3 = { x: 6, y: 258, w: 848, h: 36, t: 'Network, one rail for each local rank', net: 1 };
    S.agRail = function () {
      var o = Sim({
        id: 'agRail',
        ag: 1,
        R: 6,
        B: 6,
        cs: 18,
        init: function (r, b) {
          return r === b ? 1 << r : 0;
        },
        goal: function (r, b) {
          return 1 << b;
        },
        pos: P3,
        frames: F3,
        hubs: H3.concat([net3]),
        H: 308,
        vl: 1,
        vn: 1,
        bw: 126,
      });
      var hb = function (r) {
          return [P3[r][0] + 63, 68];
        },
        b = function (r, k) {
          return (((r >> 1) - k + 3) % 3) * 2 + (r % 2);
        };
      each(3, function (k) {
        o.step(
          [
            'Each GPU multicasts its own block in the node. At the same time, it sends the block to the next node on its rail.',
            'Each GPU multicasts the block that arrived. It also sends that block to the next node.',
            'Each GPU multicasts the last block that arrived.',
          ][k],
          function (A) {
            each(6, function (r) {
              A.cast(r, b(r, k), hb(r), [r - (r % 2), r - (r % 2) + 1]);
              if (k < 2) A.send(r, (r + 2) % 6, b(r, k), 'set', { net: 1 });
            });
          },
        );
      });
      return o;
    };
    S.rsRail = function () {
      var o = Sim({
        id: 'rsRail',
        R: 6,
        B: 6,
        cs: 18,
        init: own,
        goal: function (r, b) {
          return r === b ? 63 : 0;
        },
        pos: P3,
        frames: F3,
        hubs: H3.concat([net3]),
        H: 308,
        vl: 1,
        vn: 1,
        bw: 126,
      });
      var hb = function (r) {
        return [P3[r][0] + 63, 68];
      };
      o.step('Each GPU makes the node sum of the blocks that other nodes need on its rail.', function (A) {
        each(6, function (r) {
          each(3, function (n) {
            if (n !== r >> 1) A.gather([r - (r % 2), r - (r % 2) + 1], n * 2 + (r % 2), hb(r), r);
          });
        });
      });
      o.step(
        'Each GPU sends these sums on its rail, directly to the destination. It also makes the node sum of its own block.',
        function (A) {
          each(6, function (r) {
            each(3, function (n) {
              if (n !== r >> 1) A.send(r, n * 2 + (r % 2), n * 2 + (r % 2), 'park', { net: 1 });
            });
            A.gather([r - (r % 2), r - (r % 2) + 1], r, hb(r), r);
          });
        },
      );
      o.st.forEach(function (s, r) {
        each(6, function (b) {
          s[b] = 0;
        });
        s[r] = 63;
      });
      o.states[o.states.length - 1] = copy(o.st);
      var pk = o.steps[1].m.filter(function (m) {
        return m.via;
      });
      var got = {};
      pk.forEach(function (m) {
        var r = m.z[0];
        got[r] = got[r] || 0;
        if (got[r] & m.k) throw Error('rail overlap');
        got[r] |= m.k;
      });
      each(6, function (r) {
        var l = 3 << (r - (r % 2));
        if ((got[r] | l) !== 63 || got[r] & l) throw Error('rail goal');
      });
      return o;
    };

    var star = [];
    each(7, function (i) {
      star.push([0, i + 1]);
    });

    return S;
  })();

  /* collective animations */
  function cellArt(x, y, s, k, o, b) {
    var h = '<rect x="' + x + '" y="' + y + '" width="' + s + '" height="' + s + '" rx="3" class="cell"/>';
    if (o.R <= 4 || o.solid) {
      if (k) {
        if (o.ag || o.solid || (o.id === 'arLL' && b < 4))
          h +=
            '<rect x="' +
            (x + 2) +
            '" y="' +
            (y + 2) +
            '" width="' +
            (s - 4) +
            '" height="' +
            (s - 4) +
            '" rx="2" style="fill:' +
            col[Math.log2(k)] +
            '"/>';
        else {
          var w = (s - 4) / o.R;
          for (var r = 0; r < o.R; r++)
            if ((k >> r) & 1)
              h +=
                '<rect x="' +
                (x + 2 + r * w) +
                '" y="' +
                (y + 2) +
                '" width="' +
                (w - 0.8) +
                '" height="' +
                (s - 4) +
                '" style="fill:' +
                col[r] +
                '"/>';
        }
      }
    } else {
      if (k) {
        var f = o.ag ? 1 : pop(k) / o.R,
          H = (s - 3) * f;
        h +=
          '<rect x="' +
          (x + 1.5) +
          '" y="' +
          (y + s - 1.5 - H) +
          '" width="' +
          (s - 3) +
          '" height="' +
          H +
          '" rx="1.5" class="' +
          (f === 1 ? 'full' : 'part') +
          '"/>';
      }
      h +=
        '<text x="' +
        (x + s / 2) +
        '" y="' +
        (y + s / 2 + 3.6) +
        '" text-anchor="middle" class="' +
        (k ? 'cn' : 'cn off') +
        '">' +
        b +
        '</text>';
    }
    return h;
  }
  function geo(o) {
    var big = o.R > 4 && !o.solid,
      rg = o.rg || 0,
      cs = o.cs || 26,
      p = big ? cs + 2 : cs + 3,
      cols = o.cols || o.B,
      rows = Math.ceil(o.B / cols),
      w = o.bw || cols * p + (big ? 8 : 14),
      head = big ? 24 : 36;
    return {
      cs: cs,
      w: w,
      h: head + rows * p + (rows - 1) * rg + 6,
      c: function (r, b) {
        var q = o.pos[r],
          x0 = q[0] + (w - cols * p + (p - cs)) / 2;
        return [x0 + (b % cols) * p, q[1] + head + Math.floor(b / cols) * (p + rg)];
      },
    };
  }
  function clip(c, d, w, h) {
    var dx = d[0] - c[0],
      dy = d[1] - c[1],
      s = Math.min(dx ? w / 2 / Math.abs(dx) : 9, dy ? h / 2 / Math.abs(dy) : 9);
    return [c[0] + dx * s, c[1] + dy * s];
  }
  function qb(a, c, b) {
    var p = [];
    for (var i = 0; i <= 16; i++) {
      var t = i / 16;
      p.push([
        (1 - t) * (1 - t) * a[0] + 2 * t * (1 - t) * c[0] + t * t * b[0],
        (1 - t) * (1 - t) * a[1] + 2 * t * (1 - t) * c[1] + t * t * b[1],
      ]);
    }
    return p;
  }

  function anim(fig) {
    var o = SC[fig.dataset.an](),
      g = geo(o),
      svg = fig.querySelector('svg'),
      cap = fig.querySelector('.acap'),
      bar = fig.querySelector('.abar');
    function ctr(r) {
      return [o.pos[r][0] + g.w / 2, o.pos[r][1] + g.h / 2];
    }
    function arc(a, b, k) {
      var y = o.pos[a][1] + (k ? g.h : 0),
        A = [ctr(a)[0], y],
        B = [ctr(b)[0], y];
      return qb(A, [(A[0] + B[0]) / 2, y + (k ? 1 : -1) * (40 + Math.abs(A[0] - B[0]) * 0.22)], B);
    }
    var s = '';
    (o.frames || []).forEach(function (f) {
      s +=
        '<rect x="' +
        f.x +
        '" y="' +
        f.y +
        '" width="' +
        f.w +
        '" height="' +
        f.h +
        '" rx="8" class="frame"/><text x="' +
        (f.x + 12) +
        '" y="' +
        (f.y + 19) +
        '" class="tb">' +
        f.t +
        '</text>';
    });
    (o.links || []).forEach(function (l) {
      var a = clip(ctr(l[0]), ctr(l[1]), g.w + 8, g.h + 8),
        b = clip(ctr(l[1]), ctr(l[0]), g.w + 8, g.h + 8);
      s +=
        '<line x1="' +
        a[0] +
        '" y1="' +
        a[1] +
        '" x2="' +
        b[0] +
        '" y2="' +
        b[1] +
        '" class="lk"' +
        (o.arrow ? ' marker-end="url(#arm)"' : '') +
        '/>';
    });
    (o.arcs || []).forEach(function (l) {
      s += '<polyline points="' + arc(l[0], l[1], l[2]).join(' ') + '" class="lk"/>';
    });
    (o.pl || []).forEach(function (l) {
      s +=
        '<line x1="' +
        (o.pos[l[0]][0] + g.w) +
        '" y1="' +
        ctr(l[0])[1] +
        '" x2="' +
        o.pos[l[1]][0] +
        '" y2="' +
        ctr(l[1])[1] +
        '" class="lk"/>';
    });
    var nh = (o.hubs || []).filter(function (h) {
      return h.net;
    })[0];
    if (o.vl)
      o.pos.forEach(function (p, r) {
        var c = ctr(r)[0],
          h = o.hubs.filter(function (h) {
            return !h.net && c > h.x && c < h.x + h.w;
          })[0];
        s += '<line x1="' + c + '" y1="' + p[1] + '" x2="' + c + '" y2="' + (h.y + h.h) + '" class="lk"/>';
      });
    if (o.vr)
      o.pos.forEach(function (p, r) {
        var c = ctr(r)[0],
          h = o.hubs[1 + (r % 3)];
        s += '<line x1="' + c + '" y1="' + (p[1] + g.h) + '" x2="' + c + '" y2="' + h.y + '" class="lk"/>';
        if (r < 3) s += '<line x1="' + c + '" y1="' + p[1] + '" x2="' + c + '" y2="80" class="lk"/>';
      });
    if (o.vn)
      o.pos.forEach(function (p, r) {
        s +=
          '<line x1="' +
          ctr(r)[0] +
          '" y1="' +
          (p[1] + g.h) +
          '" x2="' +
          ctr(r)[0] +
          '" y2="' +
          nh.y +
          '" class="lk"/>';
      });
    (o.hubs || []).forEach(function (h) {
      s +=
        '<rect x="' +
        h.x +
        '" y="' +
        h.y +
        '" width="' +
        h.w +
        '" height="' +
        h.h +
        '" rx="6" class="' +
        (h.net ? 'dst' : 'cl') +
        '"/><text x="' +
        (h.rail ? h.x + 8 : h.net ? h.x + 2 : h.x + h.w / 2) +
        '" y="' +
        (h.net && !h.rail ? h.y + h.h + 17 : h.y + h.h / 2 + 4) +
        '"' +
        (h.net ? '' : ' text-anchor="middle"') +
        ' class="ti">' +
        h.t +
        '</text>';
    });
    if (o.mid)
      s +=
        '<text x="235" y="140" text-anchor="middle" class="tb">' +
        o.mid[0] +
        '</text><text x="235" y="160" text-anchor="middle" class="ti">' +
        o.mid[1] +
        '</text>';
    (o.notes || []).forEach(function (n) {
      s += '<text x="' + n[0] + '" y="' + n[1] + '" text-anchor="middle" class="ti">' + n[2] + '</text>';
    });
    s += '<g class="hop"></g>';
    o.pos.forEach(function (p, r) {
      s +=
        '<rect x="' +
        p[0] +
        '" y="' +
        p[1] +
        '" width="' +
        g.w +
        '" height="' +
        g.h +
        '" rx="6" class="gpu"/><text x="' +
        (p[0] + g.w / 2) +
        '" y="' +
        (p[1] + 16) +
        '" text-anchor="middle" class="tb">' +
        (o.names ? o.names[r] : 'GPU ' + r) +
        '</text>';
      if (o.R <= 4 || o.solid)
        for (var b = 0; b < o.B; b++) {
          if (o.hide && o.hide(r, b)) continue;
          var q = g.c(r, b);
          s +=
            '<text x="' +
            (q[0] + g.cs / 2) +
            '" y="' +
            (q[1] - 4) +
            '" text-anchor="middle" class="bh">' +
            (o.heads ? o.heads[b] : b) +
            '</text>';
        }
    });
    svg.innerHTML = s + '<g class="cells"></g><g class="toks"></g>';
    var cells = svg.querySelector('.cells'),
      toks = svg.querySelector('.toks'),
      hop = svg.querySelector('.hop');
    var tl = [{ k: 'start', d: 1300 }];
    o.steps.forEach(function (x, i) {
      tl.push({
        k: 'step',
        i: i,
        m: x.m.some(function (m) {
          return m.p || m.p0;
        })
          ? 2500
          : 1900,
        d: 0,
      });
      tl[i + 1].d = tl[i + 1].m + 700;
    });
    tl.push({ k: 'end', d: 2300 });
    var total = tl.reduce(function (a, x) {
      return a + x.d;
    }, 0);
    bar.innerHTML = o.steps
      .map(function () {
        return '<i></i>';
      })
      .join('');
    var key = fig.dataset.an.slice(0, 2);
    if (fig.dataset.an === 'aaPxn') key = 'px';
    var goal = {
        ar: 'Each GPU has the complete result.',
        ag: 'Each GPU has the blocks of all GPUs.',
        rs: 'Each GPU has its own complete block.',
        br: 'Each GPU has the data of the root.',
        gv: 'Each GPU has the data of both roots.',
        rd: 'The root has the complete sum.',
        aa: 'Each GPU has one block from each GPU.',
        px: 'Each GPU of node 1 has one block from each GPU of node 0.',
        sc: 'Each GPU has its own block.',
        ga: 'The root has the blocks of all GPUs.',
      }[key],
      first = {
        ar: 'Each GPU has a full input. Each color is the data of one GPU.',
        ag: 'Each GPU has one block.',
        rs: 'Each GPU has a full input.',
        br: 'Only the root has the data.',
        gv: 'GPU 0 and GPU 2 each have data for all GPUs.',
        rd: 'Each GPU has a full input. Each color is the data of one GPU.',
        aa: 'Each GPU has one block for each GPU.',
        px: 'Each GPU of node 0 has one block for each GPU of node 1.',
        sc: 'The root has one block for each GPU.',
        ga: 'Each GPU has one block.',
      }[key];
    var curS = -1,
      curC = '',
      nodes = [];
    function showCells(i) {
      if (i === curS) return;
      var pr = curS >= 0 && i === curS + 1 ? o.states[curS] : null;
      curS = i;
      var h = '';
      o.states[i].forEach(function (st, r) {
        st.forEach(function (k, b) {
          if (o.hide && o.hide(r, b)) return;
          var q = g.c(r, b);
          h += cellArt(q[0], q[1], g.cs, k, o, b);
          if (pr && pr[r][b] !== k && k)
            h +=
              '<rect x="' +
              (q[0] - 1.5) +
              '" y="' +
              (q[1] - 1.5) +
              '" width="' +
              (g.cs + 3) +
              '" height="' +
              (g.cs + 3) +
              '" rx="4" class="fresh"/>';
        });
      });
      cells.innerHTML = h;
    }
    function showCap(id, n, t) {
      if (id === curC) return;
      curC = id;
      cap.innerHTML =
        '<b>' + (n ? 'Step ' + n + ' of ' + o.steps.length : id === 'start' ? 'Start' : 'End') + '</b> ' + t;
      [].forEach.call(bar.children, function (e, j) {
        e.className = (n && j < n - 1) || id === 'end' ? 'done' : n && j === n - 1 ? 'now' : '';
      });
      hop.innerHTML = '';
      if (o.hops && n) {
        var d = o.hops[n - 1] * o.dir,
          h = '';
        for (var r = 0; r < o.R; r++) {
          var z = (r + d + o.R) % o.R,
            a = clip(ctr(r), ctr(z), g.w + 4, g.h + 4),
            b = clip(ctr(z), ctr(r), g.w + 10, g.h + 10);
          h +=
            '<line x1="' +
            a[0] +
            '" y1="' +
            a[1] +
            '" x2="' +
            b[0] +
            '" y2="' +
            b[1] +
            '" class="lk on" marker-end="url(#arc)"/>';
        }
        hop.innerHTML = h;
      }
    }
    function load(i) {
      toks.innerHTML = '';
      nodes = o.steps[i].m.map(function (m) {
        var cs = g.cs,
          A = m.a && g.c(m.a[0], m.a[1]),
          Z = m.z && g.c(m.z[0], m.z[1]),
          a = A ? [A[0] + cs / 2, A[1] + cs / 2] : m.p0,
          z = Z ? [Z[0] + cs / 2, Z[1] + cs / 2] : m.p,
          p = [a, z];
        if (m.via && m.via.arc !== undefined) p = [a].concat(arc(m.a[0], m.z[0], m.via.arc), [z]);
        if (m.via && m.via.sw) p = [a, [a[0], 63], [z[0], 63], z];
        if (m.via && m.via.rail !== undefined) {
          var hy = o.hubs[1 + m.via.rail];
          p = [a, [a[0], hy.y + hy.h / 2], [z[0], hy.y + hy.h / 2], z];
        }
        if (m.via && m.via.net) {
          var ny = nh.y + nh.h / 2;
          p = [a, [a[0], ny], [z[0], ny], z];
        }
        var e = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        e.setAttribute('class', 'tok');
        e.innerHTML = cellArt(-cs / 2, -cs / 2, cs, m.k, o, (m.a || m.z)[1]);
        toks.appendChild(e);
        return { e: e, p: p, a: m.t0, z: m.t1 };
      });
    }
    var loaded = -1;
    player(
      fig,
      total,
      function (t) {
        var i = 0;
        while (i < tl.length - 1 && t >= tl[i].d) {
          t -= tl[i].d;
          i++;
        }
        var x = tl[i];
        if (x.k !== 'step') {
          if (loaded >= 0) {
            toks.innerHTML = '';
            loaded = -1;
          }
          if (x.k === 'start') curS = -1;
          showCells(x.k === 'start' ? 0 : o.steps.length);
          return showCap(x.k, 0, x.k === 'start' ? first : goal);
        }
        showCap('s' + x.i, x.i + 1, o.steps[x.i].c);
        if (t < x.m) {
          if (loaded !== x.i) {
            load(x.i);
            loaded = x.i;
          }
          showCells(x.i);
          nodes.forEach(function (n) {
            var f = (t / x.m - n.a) / (n.z - n.a),
              q = along(n.p, ease(Math.max(0, Math.min(1, f))));
            n.e.style.display = f < 0 || f > 1 ? 'none' : '';
            n.e.setAttribute('transform', 'translate(' + q[0].toFixed(1) + ',' + q[1].toFixed(1) + ')');
          });
        } else {
          if (loaded >= 0) {
            toks.innerHTML = '';
            loaded = -1;
          }
          showCells(x.i + 1);
        }
      },
      1300 + 900,
    );
  }
  document.querySelectorAll('[data-an]').forEach(anim);

  /* hierarchy: one kernel, four groups of warps */
  (function () {
    var f = $('hierPipe');
    if (!f) return;
    var svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      X = 262,
      U = 52,
      N = 6,
      was = -1,
      C = ['', 'cl', 'acc'],
      L = [
        ['Scatter', 'input to staging buffers', 0, 1, 'NVLink'],
        ['Reduce', 'switch adds, NIC sends', 1, 2, 'NVLink + network'],
        ['Broadcast', 'NIC receives, switch copies', 4, 2, 'NVLink + network'],
        ['Gather', 'staging buffers to output', 5, 1, 'NVLink'],
      ];
    player(
      f,
      (N + 5 + 2.4) * 900,
      function (t) {
        var u = t / 900,
          h = '',
          r,
          c,
          x,
          w,
          now = [];
        for (r = 0; r <= 11; r++)
          h +=
            '<line x1="' +
            (X + r * U) +
            '" x2="' +
            (X + r * U) +
            '" y1="24" y2="250" class="rule"/>' +
            (r < 11
              ? '<text x="' +
                (X + r * U + U / 2) +
                '" y="16" text-anchor="middle" class="ts">' +
                r +
                '</text>'
              : '');
        L.forEach(function (l, r) {
          var y = 34 + r * 56;
          h +=
            '<text x="14" y="' +
            (y + 14) +
            '" class="tb">' +
            l[0] +
            '</text><text x="14" y="' +
            (y + 30) +
            '" class="ts">' +
            l[1] +
            '</text><text x="' +
            (X - 8) +
            '" y="' +
            (y + 14) +
            '" text-anchor="end" class="ts">' +
            l[4] +
            '</text>';
          for (c = 0; c < N; c++) {
            x = X + (c + l[2]) * U + 2;
            w = Math.max(0, Math.min(1, u - c - l[2]));
            if (w > 0 && w < 1) now.push(l[0] + ': ' + c);
            h +=
              '<rect x="' +
              x +
              '" y="' +
              y +
              '" width="' +
              (U - 4) +
              '" height="38" rx="5" class="cell"/>' +
              (w
                ? '<rect x="' +
                  x +
                  '" y="' +
                  y +
                  '" width="' +
                  ((U - 4) * w).toFixed(1) +
                  '" height="38" rx="5" class="' +
                  C[l[3]] +
                  '"/>'
                : '') +
              '<text x="' +
              (x + U / 2 - 2) +
              '" y="' +
              (y + 24) +
              '" text-anchor="middle" class="ti">' +
              c +
              '</text>';
          }
        });
        if (u < 11)
          h += '<line x1="' + (X + u * U) + '" x2="' + (X + u * U) + '" y1="22" y2="252" class="e a"/>';
        svg.innerHTML = h;
        var k = Math.min(11, Math.floor(u));
        if (k !== was) {
          was = k;
          var a = [];
          L.forEach(function (l) {
            c = k - l[2];
            if (c >= 0 && c < N) a.push(l[0] + ' ' + c);
          });
          cap.innerHTML =
            '<b>' +
            (k < 11 ? 'Time ' + k : 'End') +
            '</b> ' +
            (k < 11
              ? (a.length > 1 ? a.length + ' groups work at the same time: ' : 'One group works: ') +
                a.join(', ') +
                '.'
              : 'All chunks are in the output buffer.');
        }
      },
      4600,
    );
  })();
  /* link use: one small figure for each algorithm */
  (function () {
    var H = 371,
      B = 722,
      N4 = 48,
      F = {
        lkArNvlsTree: [
          ['H100, 2 nodes', H, 1.125, 0.125, 246],
          ['H100, 16 nodes', H, 1.125, 0.25, 183],
          ['B200, 16 nodes', B, 1.125, 0.25, 194],
        ],
        lkArColl: [
          ['Direct, H100, 16 nodes', H, 1.75, 0.125],
          ['Direct, B200, 16 nodes', B, 1.75, 0.125],
          ['With NVLS, H100, 16 nodes', H, 1.125, 0.125],
        ],
        lkAgRail: [
          ['Ring, H100, 16 nodes', H, 0.868, 0.124, 387],
          ['Rail ring, H100, 16 nodes', H, 1, 0.117],
          ['Rail ring, B200, 16 nodes', B, 1, 0.117],
        ],
        lkRsRail: [
          ['No node sum (example)', H, 0.055, 0.9375],
          ['RailA2A_LsaLD', H, 0.875, 0.117],
          ['RailA2A_LsaLDMC', H, 1, 0.117],
        ],
      };
    function r3(x) {
      return String(+x.toFixed(3));
    }
    Object.keys(F).forEach(function (id) {
      var f = $(id);
      if (!f) return;
      var svg = f.querySelector('svg'),
        cap = f.querySelector('.acap'),
        C = F[id].map(function (c) {
          var a = c[2] / c[1],
            b = c[3] / N4;
          return {
            n: c[0],
            v: [c[1], N4],
            x: [c[2], c[3]],
            t: [a, b],
            m: Math.max(a, b),
            w: c[3] && b >= a ? 1 : 0,
            p: c[4],
          };
        }),
        M = Math.max.apply(
          0,
          C.map(function (c) {
            return c.m;
          }),
        ),
        R = 4600,
        was = '',
        nw = null;
      player(
        f,
        R + 3400,
        function (t) {
          var now = (t / R) * M,
            h = '',
            dn = 0,
            w = f.clientWidth < 600;
          if (w !== nw) {
            nw = w;
            svg.setAttribute('viewBox', w ? '0 0 288 ' + C.length * 178 : '0 0 860 174');
            svg.style.minWidth = w ? '0' : '';
          }
          C.forEach(function (c, i) {
            var X = 14 + (w ? 0 : i * 286),
              W = 260,
              S = W / M,
              k = now >= c.m;
            if (k) dn++;
            if (w) h += '<g transform="translate(0 ' + i * 178 + ')">';
            h += '<text x="' + X + '" y="18" class="tb">' + c.n + '</text>';
            ['NVLink', 'NIC'].forEach(function (nm, j) {
              var y = 32 + j * 52,
                e = c.t[j] * S,
                p = Math.min(c.t[j], now) * S,
                q = c.m * S,
                idle = q - e;
              if (j && !c.t[1]) {
                h += '<text x="' + X + '" y="' + (y + 11) + '" class="ts">NIC: not used</text>';
                return;
              }
              h +=
                '<text x="' +
                X +
                '" y="' +
                (y + 11) +
                '" class="ti">' +
                nm +
                '</text><text x="' +
                (X + W) +
                '" y="' +
                (y + 11) +
                '" text-anchor="end" class="ts">' +
                r3(c.x[j]) +
                ' × size at ' +
                c.v[j] +
                ' GB/s</text>';
              h +=
                '<rect x="' +
                X +
                '" y="' +
                (y + 17) +
                '" width="' +
                q.toFixed(1) +
                '" height="20" rx="4" class="cell" stroke-dasharray="3 3"/><rect x="' +
                X +
                '" y="' +
                (y + 17) +
                '" width="' +
                e.toFixed(1) +
                '" height="20" rx="4" style="fill:color-mix(in srgb,var(' +
                (j ? '--s1' : '--s2') +
                ') 18%,var(--paper))"/><rect x="' +
                X +
                '" y="' +
                (y + 17) +
                '" width="' +
                p.toFixed(1) +
                '" height="20" rx="4" style="fill:var(' +
                (j ? '--s1' : '--s2') +
                ')"/>';
              if (now >= c.t[j] && idle > 88)
                h +=
                  '<text x="' +
                  (X + e + idle / 2).toFixed(1) +
                  '" y="' +
                  (y + 31) +
                  '" text-anchor="middle" class="ts">waits ' +
                  Math.min(99, Math.round((idle / q) * 100)) +
                  '%</text>';
            });
            h +=
              '<text x="' +
              X +
              '" y="148" class="' +
              (k ? 'tb' : 'ts') +
              '">' +
              (k ? (c.w ? 'The NIC' : 'NVLink') + ' sets the time' : 'in progress') +
              '</text><text x="' +
              X +
              '" y="166" class="ts">' +
              (k
                ? 'Links permit ' + Math.round(1 / c.m) + ' GB/s' + (c.p ? '. Model: ' + c.p + ' GB/s' : '')
                : '') +
              '</text>' +
              (w ? '</g>' : '');
          });
          svg.innerHTML = h;
          var s = dn === C.length ? 'd' : 'r';
          if (s !== was) {
            was = s;
            cap.innerHTML =
              s === 'd'
                ? '<b>Complete.</b> In each case, the link with the longer bar sets the time.'
                : '<b>The two links work at the same time.</b> Each bar fills at the speed of its link.';
          }
        },
        R + 1500,
      );
    });
  })();

  /* quiz */

  /* Puzzles */
  const PUZZLES = [
    {
      id: 'n23',
      kind: 'num',
      answer: '12',
      q: 'NVLSTree does an AllReduce on 64 nodes. How many network steps does the model count?',
      tol: 0.0,
      unit: 'steps',
      read: 'Read: <a href="#ar-nvlstree">AllReduce, NVLSTree</a>',
      why: '<p>2 × log₂(64) = 12. The sum goes up the tree in 6 steps, and the result comes down in 6 steps.</p>',
    },
    {
      id: 'e14',
      kind: 'num',
      answer: '16',
      q: 'An AllReduce of 80 MB runs on 5 nodes with 8 GPUs each. It is hierarchical, with ReduceScatter and AllGather on the rails. How many MB does each NIC send?',
      tol: 0.2,
      unit: 'MB',
      read: 'Read: <a href="#calc">Calculate the time of each tier</a>',
      why: '<p>The slice is 10 MB. 2 × 10 × 4 / 5 = 16 MB.</p>',
    },
    {
      id: 'e15',
      kind: 'num',
      answer: '48',
      q: 'The MSCCL++ plan runs on 4 nodes with 8 GPUs each. The message has 64 KiB. How many KiB does each NIC send, with the packet flags?',
      tol: 0.0,
      unit: 'KiB',
      read: 'Read: <a href="#i-ms">An MSCCL++ plan</a>',
      why: '<p>The slice is 8 KiB. Each GPU sends it to 3 nodes, and packets have two times the size: 8 × 3 × 2 = 48 KiB.</p>',
    },
    {
      id: 'e16',
      kind: 'mc',
      answer: '1',
      q: 'A hierarchical collective has a pipeline with many chunks. NVLink needs 300 µs for its bytes, and the network needs 200 µs. What is the total time?',
      options: [
        'NVLink takes 300 µs and the network takes 200 µs, thus 500 µs',
        'Approximately 300 µs',
        'Approximately 200 µs',
        '250 µs',
      ],
      read: 'Read: <a href="#r3">Do not wait for a full phase</a>',
      why: '<p>With a pipeline, the tiers operate together. The slower tier sets the time. Add a small time for the first chunk.</p>',
    },
  ];
  (function () {
    const KEY = 'nccl-internals-8-hierarchical-collectives:puzzles';
    const root = $('puzzles-viz');
    if (!root) return;
    let saved = {};
    try {
      saved = JSON.parse(localStorage.getItem(KEY) || '{}') || {};
    } catch (e) {
      saved = {};
    }
    const keep = () => {
      try {
        localStorage.setItem(KEY, JSON.stringify(saved));
      } catch (e) {
        /* private mode */
      }
    };
    const answerBody = (p) =>
      p.kind === 'mc'
        ? '<div class="opts" role="group" aria-label="Answers">' +
          p.options
            .map(
              (o, i) =>
                '<button type="button" class="opt" data-i="' +
                i +
                '"><b>' +
                'ABCDEF'[i] +
                '</b><span>' +
                o +
                '</span></button>',
            )
            .join('') +
          '</div>'
        : '<form class="numf"><input type="text" inputmode="decimal" autocomplete="off" aria-label="Your answer"><span class="mono">' +
          p.unit +
          '</span><button type="submit" class="chip">Check</button><button type="button" class="chip show">Show answer</button></form>';
    root.innerHTML =
      '<div class="qbar"><div><b class="score"></b> <span class="done"></span></div><progress max="' +
      PUZZLES.length +
      '" value="0" aria-label="Progress"></progress><button type="button" class="chip next">Next open puzzle</button><button type="button" class="chip reset">Reset</button></div>' +
      PUZZLES.map(
        (p, n) =>
          '<article class="q" id="puzzle-' +
          (n + 1) +
          '"><div class="qh"><span class="qn">' +
          (n + 1) +
          '</span><p>' +
          p.q +
          '</p></div>' +
          (p.fig ? '<div class="scroll fig-in">' + p.fig + '</div>' : '') +
          answerBody(p) +
          '<div class="ans" hidden><b class="verdict"></b>' +
          p.why +
          (p.read ? '<p class="ts-note">' + p.read + '</p>' : '') +
          '</div></article>',
      ).join('');
    const cards = [...root.querySelectorAll('.q')];
    function show(i) {
      const p = PUZZLES[i],
        q = cards[i],
        s = saved[p.id];
      q.classList.toggle('ok', !!s && s.ok);
      q.classList.toggle('no', !!s && !s.ok);
      q.querySelector('.ans').hidden = !s;
      q.querySelectorAll('.opt').forEach((o) => {
        o.disabled = !!s;
        o.classList.toggle('right', !!s && o.dataset.i === p.answer);
        o.classList.toggle('wrong', !!s && !s.ok && o.dataset.i === s.v);
      });
      q.querySelectorAll('form input, form button').forEach((x) => {
        x.disabled = !!s;
      });
      if (s)
        q.querySelector('.verdict').textContent =
          (s.ok ? '✓ Correct.' : '✗ Not correct.') +
          (p.kind === 'num'
            ? ' The answer is ' + Number(p.answer).toLocaleString('en-US') + ' ' + p.unit + '.'
            : '');
    }
    function bar() {
      const done = PUZZLES.filter((p) => saved[p.id]);
      root.querySelector('.score').textContent =
        done.filter((p) => saved[p.id].ok).length + ' / ' + PUZZLES.length;
      root.querySelector('.done').textContent = 'correct, ' + (PUZZLES.length - done.length) + ' open';
      root.querySelector('progress').value = done.length;
    }
    function answer(i, v, ok) {
      saved[PUZZLES[i].id] = { v, ok };
      keep();
      show(i);
      bar();
    }
    PUZZLES.forEach((p, i) => {
      const q = cards[i];
      q.querySelectorAll('.opt').forEach((o) => {
        o.onclick = () => answer(i, o.dataset.i, o.dataset.i === p.answer);
      });
      const f = q.querySelector('form');
      if (f) {
        const input = f.querySelector('input');
        input.oninput = () => input.setCustomValidity('');
        f.onsubmit = (e) => {
          e.preventDefault();
          const x = parseFloat(input.value.replace(/[,\s]/g, ''));
          if (!isFinite(x)) {
            input.setCustomValidity('Write a number.');
            input.reportValidity();
            return;
          }
          answer(i, input.value, Math.abs(x - Number(p.answer)) <= p.tol + 1e-9);
        };
        f.querySelector('.show').onclick = () => answer(i, '', false);
        if (saved[p.id]) input.value = saved[p.id].v;
      }
      show(i);
    });
    root.querySelector('.next').onclick = () => {
      const i = PUZZLES.findIndex((p) => !saved[p.id]);
      if (i >= 0) cards[i].scrollIntoView({ behavior: 'smooth', block: 'center' });
    };
    root.querySelector('.reset').onclick = () => {
      if (!confirm('Delete all answers?')) return;
      saved = {};
      keep();
      root.querySelectorAll('input').forEach((x) => {
        x.value = '';
      });
      PUZZLES.forEach((p, i) => show(i));
      bar();
    };
    bar();
  })();
})();
