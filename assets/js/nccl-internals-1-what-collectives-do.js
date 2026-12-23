/* NCCL Internals - 1: What Collectives Do and What They Cost
 * Figures, calculators and puzzles for _posts/2026-12-21-nccl-internals-1-what-collectives-do.md.
 * Each block below fills one container of the post. */
(function () {
  'use strict';

  var $ = function (i) {
    return document.getElementById(i);
  };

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

  /* Schedules. Each one is a list of steps on a small model of the buffers. A mask holds the set of ranks that contributed. */
  var SC = (function () {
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
    };
    var S = {};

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

    var star = [];
    each(7, function (i) {
      star.push([0, i + 1]);
    });

    return S;
  })();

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

  /* collective animations */

  function along(p, f) {
    var L = [0],
      i;
    for (i = 1; i < p.length; i++) L[i] = L[i - 1] + Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]);
    var d = f * L[L.length - 1];
    for (i = 1; i < p.length - 1 && L[i] < d; i++);
    var g = L[i] - L[i - 1] ? (d - L[i - 1]) / (L[i] - L[i - 1]) : 1;
    return [p[i - 1][0] + (p[i][0] - p[i - 1][0]) * g, p[i - 1][1] + (p[i][1] - p[i - 1][1]) * g];
  }

  /* the eight collectives: input and output only. A move is [from GPU, from cell, to GPU, to cell]. GPU 0 is the root. */
  (function () {
    var f = $('collFig');
    if (!f) return;
    var svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      btn = f.querySelector('.pbtn'),
      nar = matchMedia('(max-width: 600px)'),
      V = [5, 2, 7, 4];
    var all = function () {
        return 4;
      },
      one = function () {
        return 1;
      },
      root = function (n) {
        return function (r) {
          return r ? 0 : n;
        };
      },
      n = 'n',
      Nn = 'N × n';
    function each(n, f) {
      for (var i = 0; i < n; i++) f(i);
    }
    function mv(fn) {
      var m = [];
      each(4, function (a) {
        each(4, function (b) {
          var x = fn(a, b);
          if (x) m.push(x);
        });
      });
      return m;
    }
    /* name, section, input cells, output cells, moves, text, block number of an input cell */
    var C = {
      ar: [
        'AllReduce',
        'allreduce',
        one,
        one,
        mv(function (a, b) {
          return [a, 0, b, 0];
        }),
        'Each GPU gets the sum of the data of all GPUs.',
      ],
      ag: [
        'AllGather',
        'allgather',
        one,
        all,
        mv(function (a, b) {
          return [a, 0, b, a];
        }),
        'Each GPU gets the blocks of all GPUs, in rank order.',
        function (r) {
          return r;
        },
      ],
      rs: [
        'ReduceScatter',
        'reducescatter',
        all,
        one,
        mv(function (a, b) {
          return [a, b, b, 0];
        }),
        'NCCL adds the inputs of all GPUs. Each GPU gets only its own block of the sum.',
        function (r, c) {
          return c;
        },
      ],
      br: [
        'Broadcast',
        'broadcast',
        root(1),
        one,
        mv(function (a, b) {
          return a ? 0 : [0, 0, b, 0];
        }),
        'Each GPU gets a copy of the data of the root.',
      ],
      rd: [
        'Reduce',
        'reduce',
        one,
        root(1),
        mv(function (a, b) {
          return b ? 0 : [a, 0, 0, 0];
        }),
        'Only the root gets the sum of the data of all GPUs.',
      ],
      aa: [
        'AlltoAll',
        'alltoall',
        all,
        all,
        mv(function (a, b) {
          return [a, b, b, a];
        }),
        'Each GPU sends a different block to each GPU. No data is added.',
        function (r, c) {
          return c;
        },
      ],
      ga: [
        'Gather',
        'gather',
        one,
        root(4),
        mv(function (a, b) {
          return b ? 0 : [a, 0, 0, a];
        }),
        'Only the root gets the blocks of all GPUs.',
        function (r) {
          return r;
        },
      ],
      sc: [
        'Scatter',
        'scatter',
        root(4),
        one,
        mv(function (a, b) {
          return a ? 0 : [0, b, b, 0];
        }),
        'The root sends a different block to each GPU.',
        function (r, c) {
          return c;
        },
      ],
    };
    function txt(x, y, c, t, z, a) {
      return (
        '<text x="' +
        x.toFixed(1) +
        '" y="' +
        y.toFixed(1) +
        '" class="' +
        c +
        '"' +
        (a ? '' : ' text-anchor="middle"') +
        (z ? ' style="font-size:' + z + 'px"' : '') +
        '>' +
        t +
        '</text>'
      );
    }
    function box(x, y, s, e) {
      return (
        '<rect x="' +
        x.toFixed(1) +
        '" y="' +
        y.toFixed(1) +
        '" width="' +
        s +
        '" height="' +
        s +
        '" rx="' +
        (s < 24 ? 3 : 5) +
        '" class="cell"' +
        (e ? ' stroke-dasharray="3 3"' : '') +
        '/>'
      );
    }
    /* a cell with the data of one GPU */
    function solid(x, y, s, r, v) {
      var m = s < 24 ? 1.5 : 2.5,
        k = s < 24;
      return (
        box(x, y, s) +
        '<rect x="' +
        (x + m).toFixed(1) +
        '" y="' +
        (y + m).toFixed(1) +
        '" width="' +
        (s - 2 * m) +
        '" height="' +
        (s - 2 * m) +
        '" rx="' +
        (k ? 2 : 3) +
        '" style="fill:' +
        col[r] +
        '"/>' +
        txt(x + s / 2, y + s / 2 + (k ? 3.6 : 5), 'cb', v, k ? 10.5 : 15)
      );
    }
    /* a sum: the value, and a strip with one color for each GPU in the sum */
    function sum(x, y, s, from, v) {
      var k = s < 24,
        m = k ? 1.5 : 2.5,
        w = (s - 2 * m) / 4,
        b = k ? 4.5 : 10,
        h = box(x, y, s);
      from.forEach(function (r) {
        h +=
          '<rect x="' +
          (x + m + r * w).toFixed(2) +
          '" y="' +
          (y + s - m - b).toFixed(1) +
          '" width="' +
          w.toFixed(2) +
          '" height="' +
          b +
          '" style="fill:' +
          col[r] +
          '"/>';
      });
      return h + txt(x + s / 2, y + (k ? 10 : 20), 'cv', v, k ? 10 : 15);
    }
    var cur = 'ar',
      S = 900,
      M = 1500,
      G = 420,
      T = S + M + 3 * G + 2300,
      END = T - 60,
      now = 0,
      pl;
    function draw(t) {
      now = t;
      var c = C[cur],
        k = nar.matches,
        W = k ? 360 : 860,
        H = k ? 270 : 320,
        w = k ? 84 : 201,
        gap = k ? 6 : 12,
        x0 = k ? 3 : 10,
        s = k ? 18 : 40,
        g = k ? 2 : 6,
        Y = k ? 64 : 70,
        Z = k ? 194 : 212,
        h = '',
        tk = '',
        got = [{}, {}, {}, {}],
        num = c[6],
        add = /^(ar|rs|rd)$/.test(cur),
        rt = /^(br|rd|ga|sc)$/.test(cur);
      function gx(r) {
        return x0 + r * (w + gap);
      }
      function cx(r, n, i) {
        return gx(r) + (w - n * s - (n - 1) * g) / 2 + i * (s + g);
      }
      function val(r, i) {
        return cur === 'sc' ? V[i] : c[2](r) > 1 ? 4 * r + i + 1 : V[r];
      }
      function size(v, d) {
        return v
          ? (k
              ? d === 'in'
                ? 'in: '
                : add
                  ? 'sum: '
                  : 'out: '
              : d + 'put: ' + (d === 'out' && add ? 'sum, ' : '')) +
              (v > 1 ? Nn : n) +
              (k ? '' : ' bytes')
          : 'no ' + d + 'put';
      }
      each(4, function (r) {
        var m = gx(r) + w / 2;
        h +=
          '<rect x="' +
          gx(r) +
          '" y="2" width="' +
          w +
          '" height="' +
          (H - 4) +
          '" rx="8" class="frame"/>' +
          txt(m, 21, 'tb', 'GPU ' + r + (r || !rt ? '' : k ? ' root' : ', root')) +
          txt(m, k ? 39 : 43, 'ts', size(c[2](r), 'in')) +
          txt(m, Z + s + (k ? 27 : 34), 'ts', size(c[3](r), 'out'));
      });
      var src = {};
      c[4].forEach(function (m) {
        src[m[0]] = 1;
      });
      var by = Object.keys(src).length > 1 ? 0 : 2;
      c[4].forEach(function (m) {
        var a = [cx(m[0], c[2](m[0]), m[1]) + s / 2, Y + s / 2],
          z = [cx(m[2], c[3](m[2]), m[3]) + s / 2, Z + s / 2],
          y = (a[1] + z[1]) / 2,
          p = [],
          i,
          q,
          e,
          u = (t - S - m[by] * G) / M,
          v = val(m[0], m[1]);
        for (i = 0; i <= 20; i++) {
          q = i / 20;
          e = 1 - q;
          p.push([
            (e * e * e + 3 * e * e * q) * a[0] + (3 * e * q * q + q * q * q) * z[0],
            e * e * e * a[1] + (3 * e * e * q + 3 * e * q * q) * y + q * q * q * z[1],
          ]);
        }
        h +=
          '<path d="M' +
          a +
          ' C' +
          a[0] +
          ',' +
          y +
          ' ' +
          z[0] +
          ',' +
          y +
          ' ' +
          z +
          '" style="fill:none;stroke:' +
          col[m[0]] +
          ';stroke-width:1.5;opacity:.4"/>';
        var o = (got[m[2]][m[3]] = got[m[2]][m[3]] || { r: [], v: [], b: num && num(m[0], m[1]) });
        if (u >= 1) {
          o.r.push(m[0]);
          o.v.push(v);
        } else if (u > 0) {
          q = along(p, ease(u));
          tk += '<g class="tok">' + solid(q[0] - s / 2, q[1] - s / 2, s, m[0], v) + '</g>';
        }
      });
      each(4, function (r) {
        each(c[2](r), function (i) {
          var x = cx(r, c[2](r), i);
          h += solid(x, Y, s, r, val(r, i));
          if (num) h += txt(x + s / 2, Y - 5, 'ts', 'b' + num(r, i), k ? 9 : 0);
        });
        each(c[3](r), function (i) {
          var o = got[r][i],
            x = cx(r, c[3](r), i),
            q = o.v.reduce(function (a, b) {
              return a + b;
            }, 0);
          h += !o.v.length ? box(x, Z, s, 1) : add ? sum(x, Z, s, o.r, q) : solid(x, Z, s, o.r[0], q);
          if (num) h += txt(x + s / 2, Z + s + (k ? 11 : 14), 'ts', 'b' + o.b, k ? 9 : 0);
          if (add && o.v.length)
            h += txt(
              gx(r) + w / 2,
              Z + s + (k ? 43 : 52),
              'ti ex',
              o.v.join(k ? '+' : ' + ') + (o.v.length > 1 ? (k ? '=' : ' = ') + q : ''),
              k ? 9.5 : 12,
            );
        });
      });
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
      svg.innerHTML = h + tk;
    }
    /* key: the same cells as the figure */
    function key(t, w, h, a) {
      return (
        '<div><b>' +
        t +
        '</b><svg viewBox="0 0 ' +
        w +
        ' 66" style="width:' +
        w +
        'px;max-width:100%" role="img" aria-label="' +
        a +
        '">' +
        h +
        '</svg></div>'
      );
    }
    var q = '',
      ln = function (x, y, X) {
        return '<line x1="' + x + '" x2="' + X + '" y1="' + y + '" y2="' + y + '" class="e dash"/>';
      };
    each(4, function (r) {
      q +=
        solid(1 + r * 56, 4, 40, r, V[r]) +
        txt(21 + r * 56, 60, 'ts', 'GPU ' + r) +
        txt(49 + r * 56, 29, 'tb', r < 3 ? '+' : '=');
    });
    $('collK').innerHTML =
      key(
        'One cell',
        206,
        txt(21, 12, 'ts', 'b2') +
          ln(32, 8, 58) +
          txt(64, 12, 'ti', 'block number', 0, 1) +
          solid(1, 18, 40, 2, V[2]) +
          ln(32, 33, 58) +
          txt(64, 37, 'ti', 'value', 0, 1) +
          ln(44, 52, 58) +
          txt(64, 56, 'ti', 'color: from GPU 2', 0, 1),
        'A cell. The text b2 is the block number, the number in the cell is the value, and the color shows the GPU that had the data.',
      ) +
      key(
        'A sum',
        268,
        q + sum(225, 4, 40, [0, 1, 2, 3], 18) + txt(245, 60, 'ts', 'sum'),
        '5 plus 2 plus 7 plus 4 is 18. The strip of the sum has one color for each GPU.',
      );
    function pick(v) {
      cur = v;
      cap.innerHTML =
        '<b>' +
        C[v][0] +
        '.</b> ' +
        C[v][5] +
        (f.dataset.algos ? ' <a href="' + f.dataset.algos + '#' + C[v][1] + '">See its algorithms</a>' : '');
      if (!pl) return;
      var t = /Pause/.test(btn.textContent) ? 0 : END;
      pl.set(t);
      draw(t);
    }
    seg(
      $('collB'),
      Object.keys(C).map(function (v) {
        return [C[v][0], v];
      }),
      cur,
      pick,
    );
    pick(cur);
    pl = player(f, T, draw, END);
    nar.addEventListener('change', function () {
      draw(now);
    });
    /* equations: two collectives, one after the other. Each cell keeps its value and the GPUs that are in it. */
    (function () {
      var f = $('mathFig'),
        svg = f.querySelector('svg'),
        cap = f.querySelector('.acap'),
        btn = f.querySelector('.pbtn');
      var id = function (a, b) {
          return [a, b, b, a];
        },
        rs = function (a, b) {
          return [a, b, b, 0];
        },
        ag = function (a, b) {
          return [a, 0, b, a];
        },
        loc = function (a, b) {
          return [a, b, a, 0];
        },
        sc = function (a, b) {
          return a ? 0 : [0, b, b, 0];
        },
        ga = function (a, b) {
          return b ? 0 : [a, 0, 0, a];
        },
        red = [],
        bc = [];
      each(4, function (a) {
        each(4, function (b) {
          red.push([a, b, 0, b]);
          bc.push([0, b, a, b]);
        });
      });
      /* button, left side, step names, cells in the 3 rows, moves of the 2 steps, text */
      var E = [
        [
          'AllReduce = RS + AG',
          'AllReduce',
          ['ReduceScatter', 'AllGather'],
          [all, one, all],
          [mv(rs), mv(ag)],
          'Each GPU makes one block of the sum. Then the GPUs exchange these blocks.',
        ],
        [
          'AllReduce = Reduce + Broadcast',
          'AllReduce',
          ['Reduce', 'Broadcast'],
          [all, root(4), all],
          [red, bc],
          'One GPU gets the full sum. Then it sends a copy to all.',
        ],
        [
          'AllReduce = AG + add',
          'AllReduce',
          ['AllGather', 'add'],
          [one, all, one],
          [mv(ag), mv(loc)],
          'Each GPU gets all inputs. Then each GPU makes the same sum.',
        ],
        [
          'ReduceScatter = AlltoAll + add',
          'ReduceScatter',
          ['AlltoAll', 'add'],
          [all, all, one],
          [mv(id), mv(loc)],
          'Each GPU gets all contributions to its block. Then it adds them.',
        ],
        [
          'ReduceScatter = Reduce + Scatter',
          'ReduceScatter',
          ['Reduce', 'Scatter'],
          [all, root(4), one],
          [red, mv(sc)],
          'One GPU gets the full sum. Then it sends one block to each GPU.',
        ],
        [
          'AllGather = Gather + Broadcast',
          'AllGather',
          ['Gather', 'Broadcast'],
          [one, root(4), all],
          [mv(ga), bc],
          'One GPU gets all blocks. Then it sends a copy to all.',
        ],
        [
          'Broadcast = Scatter + AG',
          'Broadcast',
          ['Scatter', 'AllGather'],
          [root(4), one, all],
          [mv(sc), mv(ag)],
          'Each GPU gets a different block of the root. Then the GPUs exchange these blocks.',
        ],
        [
          'Reduce = RS + Gather',
          'Reduce',
          ['ReduceScatter', 'Gather'],
          [all, one, root(4)],
          [mv(rs), mv(ga)],
          'Each GPU makes one block of the sum. Then the root collects the blocks.',
        ],
      ];
      E.forEach(function (e) {
        var A = [[], [], [], []];
        each(4, function (r) {
          each(e[3][0](r), function (i) {
            A[r][i] = { r: [r], v: e[3][0](1) > 1 ? 4 * r + i + 1 : V[e[3][0](0) > 1 ? i : r], n: 1 };
          });
        });
        e.st = [A];
        e[4].forEach(function (m) {
          var B = [[], [], [], []];
          m.forEach(function (x) {
            var c = e.st[e.st.length - 1][x[0]][x[1]],
              d = (B[x[2]][x[3]] = B[x[2]][x[3]] || { r: [], v: 0, n: 0 });
            d.r = d.r.concat(c.r);
            d.v += c.v;
            d.n += c.n;
          });
          e.st.push(B);
        });
      });
      var cur = 0,
        M = 1500,
        G = 300,
        L = M + 3 * G,
        S = 900,
        H1 = 900,
        T = S + 2 * L + H1 + 2300,
        END = T - 60,
        now = 0,
        pl;
      function art(x, y, s, c, tot) {
        return tot > 1 ? sum(x, y, s, c.r, c.v) : solid(x, y, s, c.r[0], c.v);
      }
      function draw(t) {
        now = t;
        var e = E[cur],
          k = nar.matches,
          W = k ? 360 : 860,
          H = k ? 292 : 376,
          w = k ? 84 : 201,
          gap = k ? 6 : 12,
          x0 = k ? 3 : 10,
          s = k ? 18 : 40,
          g = k ? 2 : 6,
          Y = k ? [48, 148, 248] : [54, 180, 306],
          h = '',
          tk = '',
          go = [S, S + L + H1],
          ph = t < go[0] ? -1 : t < go[0] + L ? 0 : t < go[1] ? -1 : t < go[1] + L ? 1 : -1;
        function gx(r) {
          return x0 + r * (w + gap);
        }
        function cx(q, r, i) {
          var n = e[3][q](r);
          return gx(r) + (w - n * s - (n - 1) * g) / 2 + i * (s + g);
        }
        each(4, function (r) {
          h +=
            '<rect x="' +
            gx(r) +
            '" y="2" width="' +
            w +
            '" height="' +
            (H - 4) +
            '" rx="8" class="frame"/>' +
            txt(gx(r) + w / 2, 21, 'tb', 'GPU ' + r) +
            txt(gx(r) + w / 2, k ? 38 : 42, 'ts', e[3][0](r) ? 'input' : 'no input') +
            txt(gx(r) + w / 2, Y[2] + s + (k ? 14 : 19), 'ts', e[3][2](r) ? 'output' : 'no output');
        });
        var got = [e.st[0], [[], [], [], []], [[], [], [], []]],
          pills = '';
        e[4].forEach(function (m, q) {
          var src = {};
          m.forEach(function (x) {
            src[x[0]] = 1;
          });
          var by = e[2][q] === 'add' ? 1 : Object.keys(src).length > 1 ? 0 : m.length > 4 ? 2 : 2;
          m.forEach(function (x) {
            var a = [cx(q, x[0], x[1]) + s / 2, Y[q] + s / 2],
              z = [cx(q + 1, x[2], x[3]) + s / 2, Y[q + 1] + s / 2],
              y = (a[1] + z[1]) / 2,
              p = [],
              i,
              j,
              u = (t - go[q] - x[by] * G) / M,
              c = e.st[q][x[0]][x[1]],
              o = (got[q + 1][x[2]][x[3]] = got[q + 1][x[2]][x[3]] || { r: [], v: 0 });
            for (i = 0; i <= 20; i++) {
              j = i / 20;
              var d = 1 - j;
              p.push([
                (d * d * d + 3 * d * d * j) * a[0] + (3 * d * j * j + j * j * j) * z[0],
                d * d * d * a[1] + (3 * d * d * j + 3 * d * j * j) * y + j * j * j * z[1],
              ]);
            }
            h +=
              '<path d="M' +
              a +
              ' C' +
              a[0] +
              ',' +
              y +
              ' ' +
              z[0] +
              ',' +
              y +
              ' ' +
              z +
              '" style="fill:none;stroke:' +
              (c.n > 1 ? 'var(--ink2)' : col[c.r[0]]) +
              ';stroke-width:1.5;opacity:' +
              (c.n > 1 ? 0.3 : 0.4) +
              '"/>';
            if (u >= 1) {
              o.r = o.r.concat(c.r);
              o.v += c.v;
            } else if (u > 0) {
              var P = along(p, ease(u));
              tk += '<g class="tok">' + art(P[0] - s / 2, P[1] - s / 2, s, c, c.n) + '</g>';
            }
          });
          var n = q + 1 + '. ' + e[2][q],
            pw = n.length * 7.4 + 22,
            py = (Y[q] + s + Y[q + 1]) / 2;
          pills +=
            '<rect x="' +
            (W - pw) / 2 +
            '" y="' +
            (py - 12) +
            '" width="' +
            pw +
            '" height="24" rx="12" class="pill' +
            (ph === q ? ' on' : '') +
            '"/>' +
            txt(W / 2, py + 4.5, 'tb', n);
        });
        each(3, function (q) {
          each(4, function (r) {
            each(e[3][q](r), function (i) {
              var c = got[q][r][i],
                x = cx(q, r, i);
              h += c.r.length ? art(x, Y[q], s, c, e.st[q][r][i].n) : box(x, Y[q], s, 1);
            });
          });
        });
        svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
        svg.innerHTML = h + pills + tk;
      }
      function pick(i) {
        cur = i;
        cap.innerHTML = '<b>' + E[i][1] + ' = ' + E[i][2].join(' + ') + '.</b> ' + E[i][5];
        if (!pl) return;
        var t = /Pause/.test(btn.textContent) ? 0 : END;
        pl.set(t);
        draw(t);
      }
      seg(
        $('mathB'),
        E.map(function (e, i) {
          return [e[0], i];
        }),
        0,
        pick,
      );
      pick(0);
      pl = player(f, T, draw, END);
      nar.addEventListener('change', function () {
        draw(now);
      });
    })();
  })();

  /* protocol lanes. The time scale is not real. */
  (function () {
    var f = $('protoFig');
    if (!f) return;
    var svg = f.querySelector('svg'),
      N = 8,
      X0 = 196,
      X1 = 632;
    function cell(x, y, c, o) {
      return (
        '<rect x="' +
        x +
        '" y="' +
        y +
        '" width="16" height="22" rx="2" class="' +
        c +
        '"' +
        (o ? ' style="opacity:' + o + '"' : '') +
        '/>'
      );
    }
    function lane(y, n, t, out, got, wire, buf) {
      var h =
        '<text x="16" y="' +
        (y - 12) +
        '" class="tb">' +
        n +
        '</text><text x="' +
        (16 + n.length * 8 + 14) +
        '" y="' +
        (y - 12) +
        '" class="ts">' +
        t +
        '</text><rect x="16" y="' +
        y +
        '" width="166" height="46" rx="6" class="gpu"/><rect x="' +
        (X1 + 16) +
        '" y="' +
        y +
        '" width="196" height="46" rx="6" class="gpu"/><line x1="182" x2="' +
        (X1 + 16) +
        '" y1="' +
        (y + 23) +
        '" y2="' +
        (y + 23) +
        '" class="lk"/>';
      for (var i = 0; i < N; i++) {
        h += cell(24 + i * 19, y + 12, i < out ? 'cell' : 'pd');
        h += cell(X1 + 40 + i * 19, y + 12, i < got ? 'pd' : i < buf ? 'pb' : 'cell');
      }
      return h + wire;
    }
    function pk(x, y, d, w) {
      var h = '<g transform="translate(' + x.toFixed(1) + ',' + y + ')">',
        i;
      for (i = 0; i < d; i++)
        h += '<rect x="' + i * 13 + '" y="8" width="11" height="22" rx="2" class="pd"/>';
      return (
        h +
        (w ? '<rect x="' + d * 13 + '" y="8" width="' + w + '" height="22" rx="2" class="pf"/>' : '') +
        '</g>'
      );
    }
    player(
      f,
      9000,
      function (t) {
        var h = '',
          i,
          o,
          g,
          w,
          p,
          tr = 1300,
          s;
        o = g = 0;
        w = '';
        for (i = 0; i < N; i++) {
          s = 400 + i * 620;
          p = (t - s) / tr;
          if (p >= 0) o++;
          if (p >= 1) g++;
          else if (p >= 0) w += pk(X0 + p * (X1 - X0), 40, 1, 11);
        }
        h += lane(40, 'LL', 'each 8-byte item has a flag. The receiver uses it immediately.', o, g, w, 0);
        o = g = 0;
        w = '';
        for (i = 0; i < N / 2; i++) {
          s = 400 + i * 720;
          p = (t - s) / tr;
          if (p >= 0) o += 2;
          if (p >= 1) g += 2;
          else if (p >= 0) w += pk(X0 + p * (X1 - X0), 142, 2, 4);
        }
        h += lane(142, 'LL128', '120 bytes of data and one 8-byte flag move together.', o, g, w, 0);
        o = g = 0;
        w = '';
        var b = 0;
        for (i = 0; i < N / 4; i++) {
          s = 400 + i * 560;
          p = (t - s) / tr;
          if (p >= 0) o += 4;
          if (p >= 1) b += 4;
          else if (p >= 0) w += pk(X0 + p * (X1 - X0 - 40), 244, 4, 0);
        }
        p = (t - 2500) / tr;
        if (p >= 0 && p < 1)
          w +=
            '<g transform="translate(' +
            (X0 + p * (X1 - X0)).toFixed(1) +
            ',244)"><rect x="0" y="5" width="28" height="28" rx="14" class="pf"/><text x="14" y="23" text-anchor="middle" class="cn" style="fill:var(--paper)">+1</text></g>';
        if (p >= 1) {
          g = N;
        }
        h += lane(
          244,
          'Simple',
          'plain data first, then one counter update. The receiver waits for the counter.',
          o,
          g,
          w,
          b,
        );
        svg.innerHTML = h;
      },
      2300,
    );
  })();

  /* hierarchy: the path of the data */
  (function () {
    var f = $('netPath');
    if (!f) return;
    var svg = f.querySelector('svg'),
      B = [
        ['GPU', 'memory', 'acc'],
        ['Host', 'memory', 'hst'],
        ['Kernel', 'socket', 'hst'],
        ['NIC', '', 'dst'],
      ],
      xs = [14, 108, 202, 296, 486, 580, 674, 768],
      H = 760,
      P = [
        ['NVLink', 'the GPU writes directly to the other GPU', [0, 7], [0]],
        ['RDMA with GPUDirect', 'the NIC reads and writes GPU memory', [0, 3, 4, 7], [0, 0, 0]],
        ['RDMA without GPUDirect', 'the data goes through host memory', [0, 1, 3, 4, 6, 7], [0, 0, 0, 0, 0]],
        [
          'TCP',
          'the CPU copies the data into and out of the kernel',
          [0, 1, 2, 3, 4, 5, 6, 7],
          [0, 1, 0, 0, 0, 1, 0],
        ],
      ];
    function bt(i) {
      return i < 4 ? i : 7 - i;
    }
    f.querySelector('.acap').innerHTML =
      '<b>Four paths for the same chunks.</b> Each path has the same time for one move. A path with more stops has more latency.';
    player(
      f,
      H * 11,
      function (t) {
        var h = '';
        P.forEach(function (p, l) {
          var y = 40 + l * 98,
            q = p[2],
            n = q.length - 1,
            done = 0,
            tk = '',
            c,
            i,
            v,
            s,
            a,
            b;
          for (i = 0; i < n; i++)
            h +=
              '<line x1="' +
              (xs[q[i]] + 78) +
              '" x2="' +
              xs[q[i + 1]] +
              '" y1="' +
              (y + 23) +
              '" y2="' +
              (y + 23) +
              '" class="lk"/>';
          for (c = 0; c < 4; c++) {
            v = (t - 200) / H - c;
            if (v >= n) done++;
            if (v > 0 && v < n) {
              s = Math.floor(v);
              v = Math.min(1, (v - s) * 1.35);
              a = xs[q[s]] + 39;
              b = xs[q[s + 1]] + 39;
              tk +=
                '<rect x="' +
                (a + (b - a) * v - 9).toFixed(1) +
                '" y="' +
                (y + 14) +
                '" width="18" height="18" rx="4" class="' +
                (p[3][s] ? 'pf' : 'pd') +
                '" style="stroke:var(--ink);stroke-width:1.2"/>';
            }
          }
          h +=
            '<text x="14" y="' +
            (y - 10) +
            '" class="tb">' +
            p[0] +
            '</text><text x="' +
            (26 + p[0].length * 7.8) +
            '" y="' +
            (y - 10) +
            '" class="ts">' +
            p[1] +
            '</text><text x="846" y="' +
            (y - 10) +
            '" text-anchor="end" class="ts">' +
            n +
            (n > 1 ? ' moves' : ' move') +
            ', ' +
            p[3].filter(Boolean).length +
            ' by the CPU. Arrived: ' +
            done +
            ' of 4</text>';
          q.forEach(function (i) {
            var b = B[bt(i)];
            h += '<rect x="' + xs[i] + '" y="' + y + '" width="78" height="46" rx="6" class="' + b[2] + '"/>';
          });
          h += tk;
          q.forEach(function (i) {
            var b = B[bt(i)];
            h +=
              '<text x="' +
              (xs[i] + 39) +
              '" y="' +
              (y + (b[1] ? 60 : 60)) +
              '" text-anchor="middle" class="ts">' +
              b[0] +
              (b[1] ? ' ' + b[1] : '') +
              '</text>';
          });
        });
        svg.innerHTML = h;
      },
      H * 3.4,
    );
  })();

  /* quiz */

  /* Puzzles */
  const PUZZLES = [
    {
      id: 'n1',
      kind: 'num',
      answer: '30',
      q: 'A Ring AllReduce runs on 16 GPUs. How many steps does the cost model count?',
      tol: 0.0,
      unit: 'steps',
      read: 'Read: <a href="#cost">The cost model</a>',
      why: '<p>2 × (16 − 1) = 30. There are 15 steps to add and 15 steps to copy.</p>',
    },
    {
      id: 'n2',
      kind: 'mc',
      answer: '2',
      q: '8 GPUs do an AllGather. Each GPU supplies 1 MiB. Which size does the general cost model use?',
      options: ['1 MiB', '7 MiB', '8 MiB', '16 MiB'],
      read: 'Read: <a href="#why">What NCCL decides</a>',
      why: '<p>The general model uses the total output size, 8 × 1 MiB. The symmetric model uses the size of one block.</p>',
    },
    {
      id: 'n3',
      kind: 'num',
      answer: '2.4',
      q: 'Candidate A has a latency of 15 µs and a bandwidth of 80 GB/s. Candidate B has 35 µs and 240 GB/s. At which message size are they equal?',
      tol: 0.03,
      unit: 'MB',
      read: 'Read: <a href="#cost">The cost model</a>',
      why: '<p>20 µs / (1/80 − 1/240 ns per byte) = 20,000 ns × 120 bytes per ns = 2.4 MB.</p>',
    },
    {
      id: 'n4',
      kind: 'mc',
      answer: '1',
      q: 'Why does LL have the lowest bandwidth?',
      options: [
        'Its receiver waits for a memory fence after each line',
        'Half of each 16-byte line is flags',
        'It can use only one channel',
        'It sends all data through host memory',
      ],
      read: 'Read: <a href="#proto">LL, LL128, and Simple</a>',
      why: '<p>Each line has 8 bytes of data and two 4-byte flags. LL needs no fence, and that is why it is fast for small messages.</p>',
    },
    {
      id: 'n24',
      kind: 'mc',
      answer: '1',
      q: 'You set <code>NCCL_NET=Socket</code> on two HGX H100 nodes. What occurs with a large AllReduce?',
      options: [
        'NCCL uses TCP also between the GPUs in a node',
        'NVLink carries the part in the node, and TCP carries the part between the nodes',
        'NCCL cannot run, because NVLSTree needs RDMA',
        'The NIC reads GPU memory directly, and only the protocol changes',
      ],
      read: 'Read: <a href="#links">The links that the algorithms use</a>',
      why: '<p>The network plugin applies only to the NET transport. The GPUs in a node still use NVLink. TCP has no GPUDirect, so the network part goes through host memory.</p>',
    },
  ];
  (function () {
    const KEY = 'nccl-internals-1-what-collectives-do:puzzles';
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
