/* NCCL Internals - 6: Who Operates the NIC: a CPU Proxy or the GPU
 * Figures, calculators and puzzles for _posts/2027-01-06-nccl-internals-6-who-operates-the-nic.md.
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

  /* figure: one message, eight engines */
  (function () {
    var f = $('eng'),
      svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      T = 1900,
      was = '',
      cur = 0,
      pl;
    var W = {
      km: [
        [68, 208],
        [160, 208],
      ],
      kc: [
        [68, 186],
        [68, 104],
      ],
      cn: [
        [114, 104],
        [114, 140],
        [238, 140],
        [238, 72],
        [304, 72],
        [304, 180],
      ],
      cc: [
        [68, 72],
        [166, 72],
      ],
      en: [
        [214, 72],
        [304, 72],
        [304, 180],
      ],
      net: [
        [160, 208],
        [304, 208],
        [556, 208],
        [700, 208],
      ],
      sig: [
        [304, 222],
        [556, 222],
        [700, 222],
      ],
      kn: [
        [68, 230],
        [68, 276],
        [304, 276],
        [304, 236],
      ],
      nc: [
        [556, 180],
        [556, 72],
        [646, 72],
      ],
      ck: [
        [792, 104],
        [792, 186],
      ],
      mk: [
        [700, 208],
        [792, 208],
      ],
      many: [
        [160, 208],
        [304, 208],
        [556, 208],
        [700, 208],
      ],
    };
    W.cn = W.en;
    var E = [
      [
        'NCCL CPU proxy',
        ['kernel', 'memory'],
        ['Progress thread'],
        ['Progress thread'],
        [
          ['km', 0, 'Copy', 'The kernel copies a chunk to a slot in GPU memory.'],
          ['kc', 1, 'Tell CPU', 'The kernel writes the size and the tail. The progress thread polls them.'],
          ['cn', 1, 'Post', 'The thread calls isend. The plugin posts the work request.'],
          ['net', 0, 'Transfer', 'The NICs move the chunk from GPU memory to GPU memory.'],
          ['nc', 1, 'Complete', 'The progress thread of the receiver finds the completion.'],
          [
            'ck',
            1,
            'Tell GPU',
            'After a flush, the thread advances the tail. The kernel can read the chunk.',
          ],
        ],
      ],
      [
        'NCCL GIN direct',
        ['kernel', 'memory'],
        [],
        [],
        [
          ['kn', 1, 'Post', 'A GPU thread writes the WQE and rings the doorbell. No CPU thread helps.'],
          ['net', 0, 'Transfer', 'The NICs move the payload directly between the windows.'],
          ['sig', 1, 'Signal', 'The NIC adds 1 to a signal in the memory of GPU B.'],
          ['mk', 1, 'Poll', 'The kernel of GPU B polls the signal and continues.'],
        ],
      ],
      [
        'NCCL GIN proxy',
        ['kernel', 'memory'],
        ['GIN thread'],
        [],
        [
          ['kc', 1, 'Command', 'The GPU thread writes a command to a queue in CPU memory.'],
          ['cn', 1, 'Post', 'The CPU thread posts the write and the atomic add together.'],
          ['net', 0, 'Transfer', 'The NICs move the payload directly between the windows.'],
          ['sig', 1, 'Signal', 'The NIC adds 1 to a signal in the memory of GPU B.'],
          ['mk', 1, 'Poll', 'The kernel of GPU B polls the signal and continues.'],
        ],
      ],
      [
        'NCCL copy engine',
        ['stream', 'memory'],
        ['RMA thread'],
        [],
        [
          ['kc', 1, 'Start', 'One memory operation in the CUDA stream starts the puts. No kernel runs.'],
          ['cn', 1, 'Post', 'The CPU thread posts the write and the atomic add.'],
          ['net', 0, 'Transfer', 'The NICs move the payload directly between the windows.'],
          ['sig', 1, 'Signal', 'The NIC adds 1 to a signal in the memory of GPU B.'],
          ['mk', 1, 'Wait', 'The stream of GPU B waits for the value. Then a copy engine starts.'],
        ],
      ],
      [
        'MSCCL++ host',
        ['kernel', 'memory'],
        ['Proxy service'],
        [],
        [
          ['kc', 1, 'Trigger', 'The GPU thread writes a 16-byte trigger to the FIFO.'],
          ['cn', 1, 'Post', 'The proxy service posts the write and the atomic add.'],
          ['net', 0, 'Transfer', 'The NICs move the payload between the registered buffers.'],
          ['sig', 1, 'Signal', 'The NIC adds 1 to the semaphore in the memory of GPU B.'],
          ['mk', 1, 'Poll', 'The kernel of GPU B polls the semaphore and continues.'],
        ],
      ],
      [
        'MSCCL++ device',
        ['kernel', 'memory'],
        [],
        [],
        [
          [
            'kn',
            1,
            'Post',
            'A GPU thread writes two WQEs, a write and an atomic add. It rings the doorbell one time.',
          ],
          ['net', 0, 'Transfer', 'The NICs move the payload between the registered buffers.'],
          ['sig', 1, 'Signal', 'The NIC adds 1 to the semaphore in the memory of GPU B.'],
          ['mk', 1, 'Poll', 'The kernel of GPU B polls the semaphore and continues.'],
        ],
      ],
      [
        'UCCL-Tran',
        ['kernel', 'memory'],
        ['NCCL proxy', 'UCCL engine'],
        ['UCCL + NCCL'],
        [
          ['km', 0, 'Copy', 'The kernel of NCCL copies a chunk to a slot, as before.'],
          ['kc', 1, 'Tell CPU', 'The kernel writes the size and the tail. NCCL does not change.'],
          ['cc', 1, 'Hand over', 'The NCCL proxy calls isend. The call goes to a UCCL engine thread.'],
          ['en', 1, 'Post', 'The engine cuts the message into chunks and posts them on many QPs.'],
          ['many', 0, 'Transfer', 'The chunks use many paths, and they arrive in any order.'],
          ['nc', 1, 'Complete', 'The engine of the receiver records the chunks and sends acknowledgments.'],
          ['ck', 1, 'Tell GPU', 'The NCCL proxy advances the tail, as before.'],
        ],
      ],
      [
        'UCCL-EP',
        ['kernel', 'memory'],
        ['Proxy threads'],
        ['Proxy threads'],
        [
          ['kc', 1, 'Command', 'The GPU thread writes a 16-byte command to a queue in CPU memory.'],
          ['cn', 1, 'Post', 'One of four CPU threads posts the write with the standard verbs library.'],
          ['net', 0, 'Transfer', 'The NICs move the payload directly between GPU buffers.'],
          [
            'nc',
            1,
            'Immediate',
            'On EFA, an immediate value carries the counter. With native atomics, the NIC does this job.',
          ],
          ['ck', 1, 'Counter', 'The CPU thread adds the counter in the correct order. The GPU polls it.'],
        ],
      ],
    ];
    function draw(t) {
      var e = E[cur],
        S = e[4],
        n = S.length,
        i = Math.min(n - 1, Math.floor(t / T) % n),
        u = cl((t - i * T) / (T - 500)),
        h = '',
        j,
        s = S[i],
        used = {},
        cpu = 0;
      S.forEach(function (q, k) {
        used[q[0]] = 1;
        if (/^(kc|cn|cc|en|nc|ck)$/.test(q[0])) cpu++;
      });
      if (was !== cur + '.' + i) {
        was = cur + '.' + i;
        cap.innerHTML = '<b>' + (i + 1) + '. ' + s[2] + '.</b> ' + s[3];
      }
      h +=
        R(14, 150, 200, 104, 'frame', 8) +
        X(24, 168, 'GPU A', 'tb') +
        R(646, 150, 200, 104, 'frame', 8) +
        X(836, 168, 'GPU B', 'tb', 'end');
      h +=
        R(14, 26, 200, 78, e[2].length ? 'frame' : 'bx2', 8) +
        X(24, 44, 'CPU A', 'tb') +
        R(646, 26, 200, 78, e[3].length ? 'frame' : 'bx2', 8) +
        X(836, 44, 'CPU B', 'tb', 'end');
      for (var k in used) {
        if (k === 'many') {
          for (j = 0; j < 6; j++)
            h += PL(
              [
                [346, 208],
                [386, 166 + j * 17],
                [474, 166 + j * 17],
                [514, 208],
              ],
              'lk' + (s[0] === 'many' ? ' on' : ''),
            );
          h +=
            PL(
              [
                [160, 208],
                [262, 208],
              ],
              'lk',
            ) +
            PL(
              [
                [598, 208],
                [700, 208],
              ],
              'lk',
            );
        } else h += PL(W[k], 'lk' + (k === s[0] ? ' on' : ''));
      }
      h +=
        M(430, 30, 'CPU threads are in ' + cpu + ' of ' + n + ' steps', 'tb') +
        M(430, 48, cpu ? '(CPU threads: ' + (e[2].length + e[3].length) + ')' : '(no CPU thread)', 'ts');
      if (!e[2].length) h += M(114, 80, 'not in the data path', 'ts');
      else if (e[2].length === 1) h += R(24, 56, 180, 34, 'hst') + M(114, 77, e[2][0]);
      else
        h += R(24, 56, 88, 34, 'hst') + M(68, 77, e[2][0]) + R(120, 56, 88, 34, 'hst') + M(164, 77, e[2][1]);
      if (!e[3].length) h += M(746, 80, 'not in the data path', 'ts');
      else h += R(656, 56, 180, 34, 'hst') + M(746, 77, e[3][0]);
      h +=
        R(26, 186, 84, 44, 'acc') +
        M(68, 212, e[1][0]) +
        R(118, 186, 84, 44, 'bx') +
        M(160, 212, e[1][1]) +
        R(658, 186, 84, 44, 'bx') +
        M(700, 212, 'memory') +
        R(750, 186, 84, 44, 'acc') +
        M(792, 212, e[1][0]) +
        R(262, 180, 84, 56, 'dst') +
        M(304, 200, 'NIC A', 'tb') +
        R(514, 180, 84, 56, 'dst') +
        M(556, 200, 'NIC B', 'tb');
      if (s[0] === 'many') {
        for (j = 0; j < 6; j++) {
          var v = cl(u * 1.5 - [0.1, 0.3, 0, 0.4, 0.2, 0.5][j]);
          if (v > 0 && v < 1)
            h += tk(
              along(
                [
                  [160, 208],
                  [304, 208],
                  [386, 166 + j * 17],
                  [474, 166 + j * 17],
                  [556, 208],
                  [700, 208],
                ],
                ease(v),
              ),
              'pd',
              13,
            );
        }
      } else if (u < 1) h += tk(along(W[s[0]], ease(u)), s[1] ? 'pf' : 'pd');
      if (
        (used.sig &&
          u >= 1 &&
          S.slice(0, i + 1).some(function (q) {
            return q[0] === 'sig';
          })) ||
        S.slice(0, i).some(function (q) {
          return q[0] === 'sig';
        })
      )
        h += M(700, 248, 'signal + 1', 'ts');
      var w = 832 / n;
      S.forEach(function (q, k) {
        h +=
          R(14 + k * w, 312, w - 6, 30, k === i ? 'acc' : k < i ? 'cl' : 'bx2', 5) +
          M(14 + k * w + (w - 6) / 2, 331, k + 1 + ' ' + q[2], k === i ? 'tb' : 'ts');
      });
      h += X(
        14,
        366,
        'The steps of ' + e[0] + '. The time of each step is equal here. In reality, it is not.',
        'ts',
      );
      svg.innerHTML = h;
    }
    function start() {
      was = '';
      pl = player(
        f,
        1e9,
        function (t) {
          draw(t % (T * E[cur][4].length));
        },
        T * 2.4,
      );
    }
    start();
    seg(
      $('engB'),
      E.map(function (e, i) {
        return [e[0], i];
      }),
      0,
      function (v) {
        cur = v;
        was = '';
        pl.set(0);
        draw(0);
      },
    );
  })();

  /* figure: slots */
  (function () {
    var f = $('slot'),
      svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      N = 24,
      S = 8,
      U = 560,
      c = [],
      i,
      was = '';
    for (i = 0; i < N; i++) {
      var p = c[i - 1] || { f1: 0, w1: 0, a: 0, fl: 0, r1: 0 },
        b = c[i - S],
        o = {};
      o.f0 = Math.max(p.f1, b ? b.done : 0);
      o.f1 = o.f0 + 0.7;
      o.w0 = Math.max(p.w1, o.f1 + 0.4, b ? b.r1 + 0.3 : 0);
      o.w1 = o.w0 + 1;
      o.a = o.w1 + 0.7;
      o.done = o.w1 + 1.2;
      o.fl = Math.max(p.fl, o.a) + 0.5;
      o.r0 = Math.max(p.r1, o.fl);
      o.r1 = o.r0 + (i > 7 && i < 12 ? 1.9 : 0.7);
      c.push(o);
    }
    var END = c[N - 1].r1 + 1.5;
    function cnt(k, u) {
      return c.filter(function (o) {
        return o[k] <= u;
      }).length;
    }
    player(
      f,
      END * U,
      function (t) {
        var u = t / U,
          h = '',
          s,
          j,
          o,
          x,
          st,
          fill,
          g,
          tok = '';
        function slotx(s) {
          return 150 + s * 70;
        }
        h +=
          X(14, 34, 'Sender', 'tb') +
          X(14, 52, 'buffer in GPU A', 'ts') +
          X(14, 206, 'Receiver', 'tb') +
          X(14, 224, 'buffer in GPU B', 'ts');
        for (g = 0; g < 2; g++)
          for (s = 0; s < S; s++) {
            o = null;
            for (j = s; j < N; j += S) if ((g ? c[j].w0 : c[j].f0) <= u) o = j;
            x = slotx(s);
            var y = g ? 184 : 12;
            st = 'free';
            fill = 0;
            var q = o == null ? null : c[o];
            if (q) {
              if (!g) {
                if (u < q.f1) {
                  st = 'write';
                  fill = (u - q.f0) / 0.7;
                } else if (u < q.w0) {
                  st = 'ready';
                  fill = 1;
                } else if (u < q.done) {
                  st = 'send';
                  fill = 1;
                }
              } else {
                if (u < q.a) {
                  st = 'posted';
                } else if (u < q.fl) {
                  st = 'flush';
                  fill = 1;
                } else if (u < q.r0) {
                  st = 'ready';
                  fill = 1;
                } else if (u < q.r1) {
                  st = 'read';
                  fill = 1 - (u - q.r0) / (q.r1 - q.r0);
                }
              }
            }
            var busy = st !== 'free';
            h +=
              R(x, y, 62, 62, 'cell', 5) +
              (fill > 0
                ? '<rect x="' +
                  x +
                  '" y="' +
                  (y + 62 - 62 * fill).toFixed(1) +
                  '" width="62" height="' +
                  (62 * fill).toFixed(1) +
                  '" rx="5" class="pd" opacity=".75"/>'
                : '') +
              (busy && q ? M(x + 31, y + 30, String(o), 'tb') : '') +
              M(x + 31, y + 50, st, 'ti');
            h += M(x + 31, y + 76, 'slot ' + s, 'ts');
          }
        c.forEach(function (q, k) {
          var v = (u - q.w0) / (q.a - q.w0);
          if (v > 0 && v < 1) {
            var a = slotx(k % S) + 31;
            tok += tk([a, 96 + v * 80], 'pd', 20) + M(a, 100 + v * 80, String(k), 'lnn');
          }
          var r = (u - q.r1) / 0.3;
          if (r > 0 && r < 1) tok += tk([slotx(k % S) + 31, 184 - r * 80], 'pf', 12);
        });
        h +=
          tok +
          X(722, 34, 'sender kernel', 'ts') +
          X(722, 52, 'filled ' + cnt('f1', u), 'tb') +
          X(722, 74, 'done ' + cnt('done', u), 'tb') +
          X(722, 206, 'receiver proxy', 'ts') +
          X(722, 224, 'received ' + cnt('a', u), 'tb') +
          X(722, 246, 'flushed ' + cnt('fl', u), 'tb') +
          X(722, 268, 'done ' + cnt('r1', u), 'tb');
        var lim =
            cnt('f0', u) < N && c[cnt('f0', u)] && c[cnt('f0', u)].f0 > u && cnt('f1', u) === cnt('f0', u),
          inr = c.filter(function (q) {
            return q.f0 <= u && q.done > u;
          }).length;
        h +=
          R(14, 292, 832, 36, 'bx2', 6) +
          X(26, 315, 'Sender slots in use: ' + inr + ' of 8', 'tb') +
          X(
            250,
            315,
            lim && inr >= 8
              ? 'The kernel waits. All slots are full.'
              : u >= END - 1.5
                ? 'All 24 chunks are complete.'
                : c.some(function (q) {
                      return q.r0 <= u && q.r1 > u && q.r1 - q.r0 > 1;
                    })
                  ? 'The receiver kernel is slow now. Look at the number of full slots.'
                  : 'The kernel can continue.',
            'ti',
          );
        svg.innerHTML = h;
        var m = c.some(function (q) {
          return q.r0 <= u && q.r1 > u && q.r1 - q.r0 > 1;
        })
          ? 's'
          : 'n';
        if (m !== was) {
          was = m;
          cap.innerHTML =
            m === 's'
              ? '<b>The receiver is slow.</b> Full slots stay full. The sender gets no permission, and its slots also fill.'
              : '<b>24 chunks use 8 slots.</b> Chunk 8 uses slot 0 again, but only after chunk 0 is complete.';
        }
      },
      U * 9,
    );
  })();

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
  seq('cts', [
    {
      l: [
        ['Sender proxy', 'CPU thread', 'hst'],
        ['Sender NIC', '', 'dst'],
        ['Receiver NIC', '', 'dst'],
        ['Receiver proxy', 'CPU thread', 'hst'],
        ['GPU B', 'memory', 'acc'],
      ],
      m: [
        [
          3,
          0,
          1,
          'CTS: address, keys, size, tag',
          'The receiver proxy calls irecv. It writes the clear-to-send entry into the memory of the sender.',
        ],
        [
          0,
          0,
          1,
          'isend finds the entry',
          'The sender proxy calls isend. If the entry is not there, isend returns and tries again later.',
        ],
        [
          0,
          1,
          1,
          'post: write + immediate',
          'The plugin posts the work request. The last one has the immediate value.',
        ],
        [1, 2, 0, 'payload packets', 'The NIC reads the chunk from GPU memory and sends it.'],
        [2, 4, 0, 'DMA write to the slot', 'The NIC of the receiver writes the packets to GPU memory.'],
        [
          2,
          3,
          1,
          'completion, immediate value',
          'Only the write with the immediate value makes a completion at the receiver.',
        ],
        [
          3,
          4,
          1,
          'flush: read from GPU memory',
          'The read makes sure that all earlier writes are visible to the GPU.',
        ],
        [3, 4, 1, 'tail + 1', 'The kernel polls the tail. Now it can read the chunk.'],
      ],
    },
  ]);
  seq(
    'gin1',
    [
      {
        n: 'Direct: GDAKI',
        l: [
          ['GPU A', 'kernel thread', 'acc'],
          ['Work queues', 'GPU memory', 'bx'],
          ['NIC A', '', 'dst'],
          ['NIC B', '', 'dst'],
          ['GPU B', 'memory', 'acc'],
        ],
        m: [
          [
            0,
            0,
            1,
            'group sync, one thread',
            'All threads of the group finish their writes. One thread continues.',
          ],
          [0, 1, 1, 'WQE: write. WQE: atomic', 'The thread reserves two entries and writes them.'],
          [0, 2, 1, 'doorbell', 'The thread writes to a register of the NIC, directly from the GPU.'],
          [1, 2, 1, 'NIC reads the WQEs', 'The NIC reads the work requests from GPU memory.'],
          [2, 3, 0, 'payload', 'The payload goes from window to window.'],
          [3, 4, 0, 'DMA write', 'The NIC writes the payload to the window of GPU B.'],
          [
            3,
            4,
            1,
            'signal + 1',
            'The atomic add comes after the write on the same QP. Thus the signal shows that the data is there.',
          ],
          [
            2,
            0,
            1,
            'companion QP: counter',
            'A second QP writes the counter of GPU A. The kernel polls it to use the source buffer again.',
          ],
        ],
      },
      {
        n: 'Proxy',
        l: [
          ['GPU A', 'kernel thread', 'acc'],
          ['GIN thread', 'CPU', 'hst'],
          ['NIC A', '', 'dst'],
          ['NIC B', '', 'dst'],
          ['GPU B', 'memory', 'acc'],
        ],
        m: [
          [
            0,
            0,
            1,
            'group sync, one thread',
            'All threads of the group finish their writes. One thread continues.',
          ],
          [
            0,
            1,
            1,
            'command in the queue',
            'The thread writes the command to the queue in CPU memory. Each 8-byte word has a valid flag.',
          ],
          [
            1,
            1,
            1,
            'poll, up to 32 commands',
            'The CPU thread finds the valid flags. It can take several commands in one pass.',
          ],
          [1, 2, 1, 'post: write + atomic', 'The CPU thread posts two work requests with one call.'],
          [2, 3, 0, 'payload', 'The payload goes from window to window. The CPU does not touch it.'],
          [3, 4, 0, 'DMA write', 'The NIC writes the payload to the window of GPU B.'],
          [
            3,
            4,
            1,
            'signal + 1',
            'The atomic add comes after the write. No CPU thread at the receiver is necessary.',
          ],
          [2, 1, 1, 'completion', 'The CPU thread polls the completion queue.'],
          [1, 0, 1, 'counter + 1', 'The CPU writes the counter of GPU A, with GDRCopy if it is available.'],
        ],
      },
    ],
    1,
  );

  /* message rate chart */
  (function () {
    var svg = $('rateS'),
      tip = $('rateT'),
      box = $('rateViz'),
      L = [
        [100, '100 Gb/s'],
        [400, '400 Gb/s'],
        [800, '800 Gb/s'],
      ],
      x0 = 64,
      x1 = 742,
      y0 = 20,
      y1 = 330,
      a = 6,
      b = 22,
      lo = -3,
      hi = 4;
    function x(l) {
      return x0 + ((l - a) / (b - a)) * (x1 - x0);
    }
    function y(v) {
      return y1 - ((Math.log10(v) - lo) / (hi - lo)) * (y1 - y0);
    }
    function rate(g, l) {
      return ((g / 8) * 1e3) / Math.pow(2, l);
    }
    function fr(v) {
      return v >= 100
        ? Math.round(v).toLocaleString('en-US') + ' M/s'
        : v >= 1
          ? v.toFixed(1) + ' M/s'
          : v >= 0.01
            ? Math.round(v * 1e3) + ' k/s'
            : (v * 1e3).toFixed(1) + ' k/s';
    }
    var h = '',
      i;
    for (i = lo; i <= hi; i++)
      h +=
        '<line x1="' +
        x0 +
        '" x2="' +
        x1 +
        '" y1="' +
        y(Math.pow(10, i)) +
        '" y2="' +
        y(Math.pow(10, i)) +
        '" class="grid"/>' +
        X(
          x0 - 8,
          y(Math.pow(10, i)) + 4,
          ['1 k/s', '10 k/s', '100 k/s', '1 M/s', '10 M/s', '100 M/s', '1 G/s', '10 G/s'][i - lo],
          '',
          'end',
        );
    for (i = a; i <= b; i += 2) h += M(x(i), y1 + 20, bytes(Math.pow(2, i)));
    h += M((x0 + x1) / 2, y1 + 42, 'Message size');
    [
      [180, 'IBGDA, 180 M/s'],
      [1.7, 'CPU proxy, 1.7 M/s'],
    ].forEach(function (r) {
      h +=
        '<line x1="' +
        x0 +
        '" x2="' +
        x1 +
        '" y1="' +
        y(r[0]) +
        '" y2="' +
        y(r[0]) +
        '" style="stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:5 4"/>' +
        X(x1 - 4, y(r[0]) - 7, r[1], 'dl', 'end');
    });
    L.forEach(function (g, j) {
      h +=
        '<line x1="' +
        x(a) +
        '" y1="' +
        y(rate(g[0], a)) +
        '" x2="' +
        x(b) +
        '" y2="' +
        y(rate(g[0], b)) +
        '" style="stroke:' +
        col[j] +
        ';stroke-width:2"/>';
    });
    L.forEach(function (g, j) {
      h += X(x1 + 8, y(rate(g[0], b)) + 4 + [6, 2, -4][j], g[1], 'dl');
    });
    h +=
      '<line id="rateX" y1="' +
      y0 +
      '" y2="' +
      y1 +
      '" class="cross" style="display:none"/><g id="rateP"></g><rect x="' +
      x0 +
      '" y="' +
      y0 +
      '" width="' +
      (x1 - x0) +
      '" height="' +
      (y1 - y0) +
      '" fill="transparent" id="rateH"/>';
    svg.innerHTML = h;
    $('rateL').innerHTML =
      L.map(function (g, j) {
        return '<span><i style="border-color:' + col[j] + '"></i>' + g[1] + '</span>';
      }).join('') + '<span><i class="ref"></i>Measured maximum rate</span>';
    $('rateD').innerHTML =
      '<table><thead><tr><th>Message</th>' +
      L.map(function (g) {
        return '<th>' + g[1] + '</th>';
      }).join('') +
      '</tr></thead><tbody>' +
      [6, 8, 10, 12, 14, 16, 18, 19, 20, 22]
        .map(function (l) {
          return (
            '<tr><td>' +
            bytes(Math.pow(2, l)) +
            '</td>' +
            L.map(function (g) {
              return '<td>' + fr(rate(g[0], l)) + '</td>';
            }).join('') +
            '</tr>'
          );
        })
        .join('') +
      '</tbody></table>';
    $('rateH').onpointermove = function (e) {
      var r = svg.getBoundingClientRect(),
        px = ((e.clientX - r.left) * 860) / r.width,
        l = Math.max(a, Math.min(b, Math.round(a + ((px - x0) / (x1 - x0)) * (b - a)))),
        q = $('rateX');
      q.style.display = '';
      q.setAttribute('x1', x(l));
      q.setAttribute('x2', x(l));
      $('rateP').innerHTML = L.map(function (g, j) {
        return (
          '<circle cx="' +
          x(l) +
          '" cy="' +
          y(rate(g[0], l)) +
          '" r="4.5" style="fill:' +
          col[j] +
          ';stroke:var(--paper);stroke-width:2"/>'
        );
      }).join('');
      tip.style.display = 'block';
      tip.innerHTML =
        '<div><b>' +
        bytes(Math.pow(2, l)) +
        '</b></div>' +
        L.map(function (g, j) {
          return (
            '<div><span><i style="border-color:' +
            col[j] +
            '"></i>' +
            g[1] +
            '</span><b>' +
            fr(rate(g[0], l)) +
            '</b></div>'
          );
        }).join('');
      var bb = box.getBoundingClientRect(),
        tx = e.clientX - bb.left + 16;
      if (tx + 210 > bb.width) tx = Math.max(4, e.clientX - bb.left - 216);
      tip.style.left = tx + 'px';
      tip.style.top = e.clientY - bb.top + 12 + 'px';
    };
    $('rateH').onpointerleave = function () {
      tip.style.display = 'none';
      $('rateX').style.display = 'none';
      $('rateP').innerHTML = '';
    };
  })();

  /* charts */
  function chart(id, o) {
    var el = $(id),
      w = 860,
      h = 340,
      l = 56,
      r = o.right || 150,
      t = 14,
      b = 44,
      pw = w - l - r,
      ph = h - t - b,
      n = o.x.length;
    var X = function (i) {
        return l + (pw * i) / (n - 1);
      },
      Y = function (v) {
        return t + ph * (1 - v / o.max);
      },
      s = '';
    o.ticks.forEach(function (v) {
      s +=
        '<line x1="' +
        l +
        '" x2="' +
        (l + pw) +
        '" y1="' +
        Y(v) +
        '" y2="' +
        Y(v) +
        '" style="stroke:var(--line2)"/><text x="' +
        (l - 8) +
        '" y="' +
        (Y(v) + 4) +
        '" text-anchor="end">' +
        v +
        '</text>';
    });
    o.x.forEach(function (v, i) {
      s += '<text x="' + X(i) + '" y="' + (t + ph + 18) + '" text-anchor="middle">' + v + '</text>';
    });
    s += '<text x="' + (l + pw / 2) + '" y="' + (h - 6) + '" text-anchor="middle">' + o.xl + '</text>';
    if (o.ref)
      s +=
        '<line x1="' +
        l +
        '" x2="' +
        (l + pw) +
        '" y1="' +
        Y(o.ref[1]) +
        '" y2="' +
        Y(o.ref[1]) +
        '" style="stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4"/><text x="' +
        (l + 6) +
        '" y="' +
        (Y(o.ref[1]) - 6) +
        '">' +
        o.ref[0] +
        '</text>';
    o.s.forEach(function (q) {
      var c = 'var(--' + q.c + ')',
        d = q.v
          .map(function (v, i) {
            return (i ? 'L' : 'M') + X(i) + ',' + Y(v);
          })
          .join('');
      s +=
        '<path d="' +
        d +
        '" fill="none" stroke-linejoin="round" stroke-linecap="round" style="stroke:' +
        c +
        ';stroke-width:2' +
        (q.dash ? ';stroke-dasharray:6 4' : '') +
        '"/>';
      if (!q.dash)
        q.v.forEach(function (v, i) {
          s +=
            '<circle cx="' +
            X(i) +
            '" cy="' +
            Y(v) +
            '" r="4" style="fill:' +
            c +
            ';stroke:var(--paper);stroke-width:2"/>';
        });
      if (q.dl !== undefined)
        s +=
          '<text class="dl" x="' +
          (l + pw + 10) +
          '" y="' +
          (Y(q.v[n - 1]) + 4 + (q.dl || 0)) +
          '">' +
          q.n +
          '</text>';
    });
    s +=
      '<line class="ch" y1="' +
      t +
      '" y2="' +
      (t + ph) +
      '" style="stroke:var(--mute);display:none"/><rect x="' +
      (l - 20) +
      '" y="' +
      t +
      '" width="' +
      (pw + 40) +
      '" height="' +
      ph +
      '" fill="transparent" class="hit"/>';
    el.innerHTML =
      '<div class="vt">' +
      o.t +
      '</div><div class="vs">' +
      o.u +
      '</div><div class="lg">' +
      o.s
        .map(function (q) {
          return (
            '<span><i class="' +
            (q.dash ? 'ref' : '') +
            '" style="' +
            (q.dash ? '' : 'border-color:var(--' + q.c + ')') +
            '"></i>' +
            q.n +
            '</span>'
          );
        })
        .join('') +
      '</div><div class="scroll"><svg viewBox="0 0 ' +
      w +
      ' ' +
      h +
      '" role="img" aria-label="' +
      o.t +
      '">' +
      s +
      '</svg></div><div class="tip"></div><details><summary>Show the data as a table</summary><div class="tbl"><table><thead><tr><th>' +
      o.xl +
      '</th>' +
      o.s
        .map(function (q) {
          return '<th>' + q.n + '</th>';
        })
        .join('') +
      '</tr></thead><tbody>' +
      o.x
        .map(function (v, i) {
          return (
            '<tr><td>' +
            v +
            '</td>' +
            o.s
              .map(function (q) {
                return '<td>' + q.v[i] + '</td>';
              })
              .join('') +
            '</tr>'
          );
        })
        .join('') +
      '</tbody></table></div></details>';
    var svg = el.querySelector('svg'),
      tip = el.querySelector('.tip'),
      ch = el.querySelector('.ch'),
      hit = el.querySelector('.hit');
    hit.addEventListener('pointermove', function (e) {
      var R = svg.getBoundingClientRect(),
        P = el.getBoundingClientRect(),
        x = ((e.clientX - R.left) * w) / R.width,
        i = Math.max(0, Math.min(n - 1, Math.round(((x - l) / pw) * (n - 1))));
      ch.style.display = '';
      ch.setAttribute('x1', X(i));
      ch.setAttribute('x2', X(i));
      tip.innerHTML =
        '<div><span>' +
        o.x[i] +
        (o.xu || '') +
        '</span></div>' +
        o.s
          .slice()
          .sort(function (a, b) {
            return b.v[i] - a.v[i];
          })
          .map(function (q) {
            return (
              '<div><span><i style="border-color:' +
              (q.dash ? 'var(--ink2)' : 'var(--' + q.c + ')') +
              '"></i>' +
              q.n +
              '</span><b>' +
              q.v[i] +
              '</b></div>'
            );
          })
          .join('');
      tip.style.display = 'block';
      var px = e.clientX - P.left;
      tip.style.left = (px > P.width / 2 ? px - tip.offsetWidth - 16 : px + 16) + 'px';
      tip.style.top = e.clientY - P.top - 20 + 'px';
    });
    hit.addEventListener('pointerleave', function () {
      tip.style.display = 'none';
      ch.style.display = 'none';
    });
  }

  var wp = ['1', '2', '4', '8', '16', '32', '64', '128', '256'];
  chart('shareChart', {
    t: 'Message rate of direct posting, by QP sharing mode',
    u: 'M writes/s, 8-byte writes. Data: UCCL DistML [D2].',
    xl: 'Warps that post',
    xu: ' warps',
    max: 21,
    ticks: [0, 5, 10, 15, 20],
    right: 150,
    x: wp,
    s: [
      { n: 'One QP per CTA', c: 's1', dl: 0, v: [0.3, 0.52, 0.74, 0.86, 1.8, 3.43, 7.08, 12.46, 20.22] },
      { n: 'One QP per warp', c: 's2', dl: -4, v: [0.65, 1.25, 1.85, 1.98, 2.91, 3.47, 3.17, 2.96, 2.94] },
      { n: 'One QP for the GPU', c: 's3', dl: 6, v: [0.24, 0.49, 0.58, 0.69, 0.94, 0.82, 0.84, 1.1, 1.08] },
    ],
  });
  chart('dpChart', {
    t: 'Message rate of the best direct mode and two proxies',
    u: 'M writes/s, 8-byte writes. The reference line is the rate that 7,168-byte tokens need at 400 Gb/s. Data: UCCL DistML [D2].',
    xl: 'Warps that post',
    xu: ' warps',
    max: 21,
    ticks: [0, 5, 10, 15, 20],
    right: 150,
    ref: ['7 KB tokens at 400 Gb/s: 6.98 M/s', 6.98],
    x: wp,
    s: [
      { n: 'Direct, QP per CTA', c: 's1', dl: 0, v: [0.3, 0.52, 0.74, 0.86, 1.8, 3.43, 7.08, 12.46, 20.22] },
      { n: 'KIWI proxy', c: 's3', dl: 4, v: [2.13, 1.8, 2.04, 1.75, 2.85, 4.37, 5.84, 7.08, 7.56] },
      { n: 'UCCL-EP proxy', c: 's4', dl: 0, v: [0.79, 1.57, 2.06, 2.03, 3, 4.37, 6.17, 8.68, 12.71] },
    ],
  });

  /* shared SQ simulator */
  (function () {
    var T, slots, rs, rd, pi, db, msg;
    var nm = ['A', 'B', 'C', 'D'],
      st = ['Reserve', 'Write WQE', 'Mark ready', 'Submit'];
    function reset() {
      T = nm.map(function () {
        return { s: 0, i: -1 };
      });
      slots = [];
      for (var i = 0; i < 8; i++) slots.push({ k: 'empty', t: '' });
      rs = 0;
      rd = 0;
      pi = 0;
      db = 0;
      msg = 'All indexes are 0. Select a thread to make its first step.';
      draw();
    }
    function step(k) {
      var t = T[k],
        n = nm[k];
      if (t.s === 0) {
        if (rs - pi >= 8) {
          msg = 'The ring is full. Thread ' + n + ' must poll the CQ first.';
          return draw();
        }
        t.i = rs++;
        slots[t.i % 8] = { k: 'res', t: n, i: t.i };
        t.s = 1;
        msg = 'Thread ' + n + ' did an atomic add on the reserved index and got slot ' + t.i + '.';
      } else if (t.s === 1) {
        slots[t.i % 8].k = 'wr';
        t.s = 2;
        msg = 'Thread ' + n + ' wrote 64 bytes in slot ' + t.i + '. The NIC must not read the slot yet.';
      } else if (t.s === 2) {
        if (rd !== t.i) {
          msg =
            'Thread ' +
            n +
            ' must wait. The ready index is ' +
            rd +
            ', and its slot is ' +
            t.i +
            '. Slot ' +
            rd +
            ' belongs to thread ' +
            slots[rd % 8].t +
            ', which is not complete.';
        } else {
          rd++;
          slots[t.i % 8].k = 'rdy';
          t.s = 3;
          msg = 'The ready index is now ' + rd + '. All slots before ' + rd + ' contain complete WQEs.';
        }
      } else {
        var want = t.i + 1;
        if (pi >= want) {
          msg =
            'Thread ' +
            n +
            ' does not ring. The submitted index is ' +
            pi +
            ', so a different thread already rang for slot ' +
            t.i +
            '.';
        } else {
          var m = want - pi;
          pi = want;
          db++;
          msg =
            'Thread ' +
            n +
            ' rang the doorbell with index ' +
            pi +
            '. This one doorbell submitted ' +
            m +
            ' WQE' +
            (m > 1 ? 's' : '') +
            '.';
          slots.forEach(function (s) {
            if (s.i !== undefined && s.i < pi) s.k = 'sub';
          });
        }
        t.s = 0;
      }
      draw();
    }
    function draw() {
      $('simBtns').innerHTML = '';
      T.forEach(function (t, k) {
        var b = document.createElement('button');
        b.type = 'button';
        b.className = 'chip';
        b.textContent = nm[k] + ': ' + st[t.s] + (t.s ? ' (' + t.i + ')' : '');
        b.onclick = function () {
          step(k);
        };
        $('simBtns').appendChild(b);
      });
      var c = { empty: 'bx', res: 'hst', wr: 'acc', rdy: 'dst', sub: 'bx2' },
        l = { empty: 'empty', res: 'reserved', wr: 'written', rdy: 'ready', sub: 'submitted' },
        h = '<text x="20" y="20" class="lane">SEND QUEUE, 8 SLOTS</text>';
      slots.forEach(function (s, i) {
        var x = 20 + i * 115;
        h +=
          '<rect x="' +
          x +
          '" y="32" width="108" height="60" rx="6" class="' +
          c[s.k] +
          '"/><text x="' +
          (x + 10) +
          '" y="54" class="tb">' +
          (s.i === undefined ? i : s.i) +
          (s.t ? ' · ' + s.t : '') +
          '</text><text x="' +
          (x + 10) +
          '" y="76" class="ti">' +
          l[s.k] +
          '</text>';
      });
      [
        ['reserved', rs, 'arh', 'h'],
        ['ready', rd, 'ard', 'd'],
        ['submitted', pi, 'arm', 'dash'],
      ].forEach(function (q, j) {
        var x = 20 + (q[1] % 8) * 115 + 12 + (2 - j) * 30;
        h +=
          '<line x1="' +
          x +
          '" y1="' +
          (118 + j * 24) +
          '" x2="' +
          x +
          '" y2="96" class="e ' +
          q[3] +
          '" marker-end="url(#' +
          q[2] +
          ')"/><text x="' +
          (x + 6) +
          '" y="' +
          (124 + j * 24) +
          '" class="ti">' +
          q[0] +
          ' = ' +
          q[1] +
          '</text>';
      });
      h +=
        '<text x="20" y="204" class="ts">Doorbells: ' +
        db +
        '. Submitted WQEs: ' +
        pi +
        '. The simulator permits the NIC to complete submitted WQEs immediately.</text>';
      $('simSvg').innerHTML = h;
      $('simDesc').textContent = msg;
    }
    $('simReset').onclick = reset;
    $('simRand').onclick = function () {
      step(Math.floor(Math.random() * 4));
    };
    reset();
  })();

  /* QP count */
  (function () {
    var M = 1,
      H = 0;
    function r() {
      var n = Math.pow(2, +$('qN').value),
        p = H === 0 ? n - 8 : H === 1 ? n / 8 - 1 : 2;
      $('qNv').textContent = n.toLocaleString('en-US');
      p = Math.max(p, 0);
      var q = p * M,
        k = q * 375;
      out($('qOut'), [
        ['RDMA PEERS', p.toLocaleString('en-US'), 'for each GPU, with 8 GPUs in each node'],
        ['QPS FOR EACH GPU', q.toLocaleString('en-US'), 'one NIC for each GPU', q > 4000 ? 'hst' : ''],
        ['QP STATE', bytes(k), 'with 375 bytes for each QP (ConnectX-5 value from [SR])'],
        ['RINGS', bytes(q * 128 * 128), '128 slots, SQ and CQ, in GPU memory'],
      ]);
    }
    seg(
      $('qM'),
      [
        ['1', 1],
        ['2', 2],
        ['4', 4],
        ['8', 8],
      ],
      1,
      function (v) {
        M = v;
        r();
      },
    );
    seg(
      $('qT'),
      [
        ['All GPUs, direct', 0],
        ['Two hops, same rail', 1],
        ['Ring, 2 neighbors', 2],
      ],
      0,
      function (v) {
        H = v;
        r();
      },
    );
    $('qN').oninput = r;
    r();
  })();

  /* quiz */

  /* Puzzles */
  const PUZZLES = [
    {
      id: 'r15',
      kind: 'num',
      answer: '16',
      q: 'A GPU opens one direct QP to each of 1,024 peers. Each SQ has 128 WQE slots of 64 bytes. Each CQ has 128 CQEs of 64 bytes. How much GPU memory do the rings use?',
      tol: 0.8,
      unit: 'MB',
      read: 'Read: <a href="#sharing">How many QPs, and which threads share them</a>',
      why: '<p>1,024 × 128 × (64 + 64) = 16,777,216 bytes = 16 MB. The memory is small. The cost in the NIC cache and the setup time are more important.</p>',
    },
    {
      id: 'r39',
      kind: 'mc',
      answer: '1',
      q: 'The chart shows the rate of 8-byte direct writes for 1 to 256 warps, with three QP sharing modes. Which line is "one QP for each CTA"?',
      fig: '<svg aria-label="Figure for puzzle 39" role="img" viewBox="0 0 960 250"><line class="rule" x1="80" x2="780" y1="210" y2="210"/><line class="rule" x1="80" x2="780" y1="160" y2="160"/><line class="rule" x1="80" x2="780" y1="110" y2="110"/><line class="rule" x1="80" x2="780" y1="60" y2="60"/><text class="ts" x="40" y="214">0</text><text class="ts" x="40" y="164">7</text><text class="ts" x="40" y="114">14</text><text class="ts" x="40" y="64">21</text><text class="ts" x="20" y="30">M writes/s</text><line class="e a" x1="80" x2="167" y1="208" y2="206"/><line class="e a" x1="167" x2="255" y1="206" y2="205"/><line class="e a" x1="255" x2="342" y1="205" y2="204"/><line class="e a" x1="342" x2="430" y1="204" y2="197"/><line class="e a" x1="430" x2="517" y1="197" y2="186"/><line class="e a" x1="517" x2="605" y1="186" y2="159"/><line class="e a" x1="605" x2="692" y1="159" y2="121"/><line class="e a" x1="692" x2="780" y1="121" y2="66"/><line class="e d" x1="80" x2="167" y1="205" y2="201"/><line class="e d" x1="167" x2="255" y1="201" y2="197"/><line class="e d" x1="255" x2="342" y1="197" y2="196"/><line class="e d" x1="342" x2="430" y1="196" y2="189"/><line class="e d" x1="430" x2="517" y1="189" y2="185"/><line class="e d" x1="517" x2="605" y1="185" y2="187"/><line class="e d" x1="605" x2="692" y1="187" y2="189"/><line class="e d" x1="692" x2="780" y1="189" y2="189"/><line class="e h" x1="80" x2="430" y1="208" y2="203"/><line class="e h" x1="430" x2="780" y1="203" y2="202"/><text class="tb" x="792" y="70">A</text><text class="tb" x="792" y="190">B</text><text class="tb" x="792" y="212">C</text><text class="ts" x="76" y="234">1</text><text class="ts" x="338" y="234">8</text><text class="ts" x="508" y="234">32</text><text class="ts" x="766" y="234">256 warps</text></svg>',
      options: ['Line B', 'Line A', 'The chart does not show it', 'Line C'],
      read: 'Read: <a href="#sharing">How many QPs, and which threads share them</a>',
      why: '<p>Line A increases up to 20 M/s, because the warps in a CTA share one QP and one doorbell. Line B is one QP for each warp: it is good at the start, and then it decreases. Line C is one QP for the full GPU.</p>',
    },
    {
      id: 'r41',
      kind: 'num',
      answer: '3',
      q: 'A shared SQ has this state. Each cell shows what a thread did with the slot. What is the largest producer index that the GPU can put in the doorbell?',
      fig: '<svg aria-label="Figure for puzzle 41" role="img" viewBox="0 0 960 110"><rect class="dst" height="40" rx="3" width="130" x="60" y="24"/><text class="ti" text-anchor="middle" x="125" y="48">0: ready</text><rect class="dst" height="40" rx="3" width="130" x="196" y="24"/><text class="ti" text-anchor="middle" x="261" y="48">1: ready</text><rect class="dst" height="40" rx="3" width="130" x="332" y="24"/><text class="ti" text-anchor="middle" x="397" y="48">2: ready</text><rect class="hst" height="40" rx="3" width="130" x="468" y="24"/><text class="ti" text-anchor="middle" x="533" y="48">3: reserved</text><rect class="acc" height="40" rx="3" width="130" x="604" y="24"/><text class="ti" text-anchor="middle" x="669" y="48">4: written</text><rect class="bx2" height="40" rx="3" width="130" x="740" y="24"/><text class="ti" text-anchor="middle" x="805" y="48">5: empty</text><text class="ts" x="604" y="92">reserved index = 5</text></svg>',
      tol: 0.0,
      unit: '',
      read: 'Read: <a href="#ibgda">IBGDA: the GPU kernel does the work of the driver</a>',
      why: '<p>The producer index is the number of slots that are ready without a gap. Slot 3 is reserved, but its WQE is not complete. Slot 4 is complete, but it must wait. Thus the index is 3, for the slots 0, 1, and 2.</p>',
    },
    {
      id: 'r42',
      kind: 'mc',
      answer: '3',
      q: 'A person removes the "wait for ready" step to make the post faster. Thread B reserved slot 3 and is slow. Thread C finished slot 4 and rings the doorbell with index 5. What does the NIC do?',
      options: [
        'It reads the owner bit of slot 3 and stops',
        'It waits until the bytes in slot 3 change',
        'It executes slot 4 and then slot 3',
        'It executes the old bytes in slot 3',
      ],
      read: 'Read: <a href="#ibgda">IBGDA: the GPU kernel does the work of the driver</a>',
      why: '<p>A send WQE has no valid bit for the NIC to check. The producer index says that slots 0 to 4 are complete. The old WQE can write old data to an old address. That is memory corruption without an error.</p>',
    },
    {
      id: 'r43',
      kind: 'num',
      answer: '14',
      q: 'A GPU-to-CPU FIFO has 1,024 slots. The head is 5,000. The tail cache on the GPU is 3,990. The real tail on the host is 4,500. How many more commands can the GPU push before it must read the tail across PCIe?',
      fig: '<svg aria-label="Figure for puzzle 43" role="img" viewBox="0 0 960 120"><line class="e" x1="60" x2="900" y1="60" y2="60"/><rect class="hst" height="28" rx="3" width="8" x="200" y="46"/><text class="ti" text-anchor="middle" x="204" y="64"></text><rect class="cl" height="28" rx="3" width="8" x="480" y="46"/><text class="ti" text-anchor="middle" x="484" y="64"></text><rect class="acc" height="28" rx="3" width="8" x="760" y="46"/><text class="ti" text-anchor="middle" x="764" y="64"></text><text class="ts" x="150" y="100">tail cache 3990</text><text class="ts" x="430" y="100">real tail 4500</text><text class="ts ta" x="730" y="100">head 5000</text></svg>',
      tol: 0.0,
      unit: 'commands',
      read: 'Read: <a href="#a-gpu-to-cpu-queue-and-a-proxy">A GPU-to-CPU queue and a proxy</a>',
      why: '<p>The GPU uses only its cache: 3,990 + 1,024 = 5,014. The limit minus the head is 14. After that, it reads the real tail and gets 510 more slots. An old tail is safe: it can only show too few free slots.</p>',
    },
    {
      id: 'r44',
      kind: 'num',
      answer: '0',
      q: 'The same FIFO has 1,024 slots. In lap 0, the GPU writes the parity bit 1. Which parity bit does it write for the command with head = 3,500?',
      tol: 0.0,
      unit: '',
      read: 'Read: <a href="#a-gpu-to-cpu-queue-and-a-proxy">A GPU-to-CPU queue and a proxy</a>',
      why: '<p>3,500 / 1,024 = 3, thus lap 3. The parity is (3 &amp; 1) ^ 1 = 0. Laps 0 and 2 use 1, and laps 1 and 3 use 0.</p>',
    },
    {
      id: 'r46',
      kind: 'mc',
      answer: '0',
      q: 'GPUNetIO rings the doorbell, then writes the doorbell record, and then rings again. What can go wrong without the second ring?',
      fig: '<svg aria-label="Figure for puzzle 46" role="img" viewBox="0 0 960 80"><rect class="dst" height="48" rx="6" width="250" x="30" y="14"/><text class="tb td" x="40" y="32">1 · doorbell, PI = 7</text><text class="ti" x="40" y="48">early</text><rect class="cl" height="48" rx="6" width="250" x="350" y="14"/><text class="tb tc" x="360" y="32">2 · record = 7</text><text class="ti" x="360" y="48">in memory</text><rect class="dst" height="48" rx="6" width="250" x="670" y="14"/><text class="tb td" x="680" y="32">3 · doorbell, PI = 7</text><text class="ti" x="680" y="48">again</text><line class="e" marker-end="url(#ar)" x1="280" x2="348" y1="38" y2="38"/><line class="e" marker-end="url(#ar)" x1="600" x2="668" y1="38" y2="38"/></svg>',
      options: [
        'The NIC can drop the first doorbell, read an old record, and not see the new WQE',
        'The remote NIC does not get the rkey',
        'The NIC executes each WQE two times, because the record and the register are different',
        'The SQ lock stays closed',
      ],
      read: 'Read: <a href="#ibgda">IBGDA: the GPU kernel does the work of the driver</a>',
      why: '<p>The early doorbell is an optimization. If the NIC drops it, the NIC uses the record for recovery, and the record can still be old. The second doorbell comes after the record, so it closes this gap.</p>',
    },
    {
      id: 'r47',
      kind: 'num',
      answer: '1008',
      q: 'A job has 64 nodes with 8 GPUs each. Each GPU sends directly to all GPUs in other nodes, with 2 RC QPs for each peer. How many QPs does each GPU need?',
      tol: 0.0,
      unit: 'QPs',
      read: 'Read: <a href="#sharing">How many QPs, and which threads share them</a>',
      why: '<p>(64 × 8 − 8) × 2 = 504 × 2 = 1,008. With 8 GPUs and one NIC for each GPU, each NIC must keep 1,008 QP contexts active.</p>',
    },
    {
      id: 'r49',
      kind: 'mc',
      answer: '2',
      q: 'A scheduler on the CPU knows that 200 MB of KV cache must go from GPU A to GPU B in a different node. Which design is the best start?',
      options: [
        'Send and receive with one page for each message',
        'IBGDA with one QP for each warp',
        'One-sided RDMA that the CPU posts, with many WQEs for each doorbell',
        'A GPU-to-CPU FIFO with four proxy threads and one QP for each thread',
      ],
      read: 'Read: <a href="#choose">Direct or proxy: how to decide</a>',
      why: '<p>The destination is known and the transfer is large. The control path is a very small part of the time. GPU-initiated control adds complexity and gives no benefit.</p>',
    },
    {
      id: 'e1',
      kind: 'num',
      answer: '12.2',
      q: 'A link has 400 Gb/s (50 GB/s). Each message has 4 KiB. How many million messages in one second fill the link? Give one decimal.',
      tol: 0.15,
      unit: 'million/s',
      read: 'Read: <a href="#rate">The command rate</a>',
      why: '<p>50 × 10⁹ / 4096 = 12.2 million messages in one second. The old CPU proxy in the chart cannot do this.</p>',
    },
    {
      id: 'e2',
      kind: 'mc',
      answer: '3',
      q: 'A Tree AllReduce in NCCL runs between two nodes. Who calls the send function of the network plugin?',
      options: [
        'The GPU kernel',
        'The service thread',
        'The NIC of the receiver',
        'The progress thread of the sender',
      ],
      read: 'Read: <a href="#proxy">The NCCL CPU proxy</a>',
      why: '<p>The kernel only writes the data and the counters. The progress thread sees them and calls isend.</p>',
    },
    {
      id: 'e3',
      kind: 'num',
      answer: '4',
      q: 'An NCCL connection uses the Simple protocol with the default buffer. The receiver kernel stops. How many MiB can the sender kernel write to its slots before it must wait, if no slot becomes free?',
      tol: 0.0,
      unit: 'MiB',
      read: 'Read: <a href="#proxy">Eight slots</a>',
      why: '<p>There are 8 slots of 512 KiB. After 8 chunks, the sender needs a credit.</p>',
    },
    {
      id: 'e4',
      kind: 'mc',
      answer: '0',
      q: 'Why does the receiver proxy do a flush for the Simple protocol?',
      options: [
        'To make sure that earlier writes of the NIC are visible to the GPU',
        'To make the NIC faster',
        'To empty the completion queue',
        'To free the slot',
      ],
      read: 'Read: <a href="#proxy">What the receiver does</a>',
      why: '<p>The completion comes to the CPU. The payload goes to the GPU on a different path. The read makes sure that the payload is in GPU memory.</p>',
    },
    {
      id: 'e5',
      kind: 'mc',
      answer: '0',
      q: 'Why does the LL protocol not need this flush?',
      options: [
        'The kernel polls a flag in each line',
        'LL uses TCP',
        'The NIC does the flush for LL',
        'LL has only one slot',
      ],
      read: 'Read: <a href="#proxy">What the receiver does</a>',
      why: '<p>The flag is in the same line as the data. If the flag is new, the data is new.</p>',
    },
    {
      id: 'e6',
      kind: 'mc',
      answer: '2',
      q: 'You move a kernel with gin.put to a cluster where the NIC has no direct backend. What stays the same?',
      options: ['GDAKI', 'Proxy', 'The GIN interface', 'The doorbell'],
      read: 'Read: <a href="#gintypes">Two ways to do the same call</a>',
      why: '<p>NCCL selects a backend at the start. The proxy backend executes the same calls.</p>',
    },
    {
      id: 'e7',
      kind: 'mc',
      answer: '2',
      q: 'An AllReduce of 256 MiB runs on 4 HGX nodes with NCCL 2.32.7 and default settings. Which engine moves the data between the nodes?',
      options: ['IBGDA, because the message is large', 'The copy engines', 'The CPU proxy', 'MSCCL++'],
      read: 'Read: <a href="#ginwhen">When NCCL itself uses GIN</a>',
      why: '<p>The rail kernels with GIN exist only for ReduceScatter and AllGather. The Ring and Tree kernels with GIN are off by default.</p>',
    },
    {
      id: 'e8',
      kind: 'mc',
      answer: '0',
      q: 'Why does the copy-engine path of NCCL not support ReduceScatter?',
      options: [
        'A copy engine cannot add numbers',
        'The NIC has only one QP',
        'The CPU is too slow',
        'NVLink has no multicast',
      ],
      read: 'Read: <a href="#ce">The third way: no kernel</a>',
      why: '<p>Copy engines only copy. A reduction needs compute units or the switch.</p>',
    },
  ];
  (function () {
    const KEY = 'nccl-internals-6-who-operates-the-nic:puzzles';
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
