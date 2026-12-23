/* NCCL Internals - 7: Beyond NCCL: MSCCL++ and UCCL
 * Figures, calculators and puzzles for _posts/2027-01-08-nccl-internals-7-beyond-nccl-mscclpp-uccl.md.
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

  /* nav position */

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

  seq('efa', [
    {
      l: [
        ['GPU A', 'kernel', 'acc'],
        ['Proxy A', 'CPU thread', 'hst'],
        ['Proxy B', 'CPU thread', 'hst'],
        ['Counter', 'CPU memory', 'bx'],
        ['GPU B', 'kernel', 'acc'],
      ],
      m: [
        [
          0,
          1,
          1,
          '3 commands: write + add',
          'The kernel writes three commands. Each one is a write with an add to the same counter.',
        ],
        [
          1,
          2,
          0,
          'data 0, seq 0',
          'The proxy posts writes with an immediate value. The value has the number of the write.',
        ],
        [1, 2, 0, 'data 2, seq 2 (early)', 'The network changes the order. Write 2 arrives before write 1.'],
        [2, 3, 1, 'add for seq 0', 'Number 0 is the next expected number. The proxy applies it immediately.'],
        [2, 2, 1, 'hold seq 2', 'Number 1 is not here. The proxy holds the add of number 2.'],
        [1, 2, 0, 'data 1, seq 1', 'Write 1 arrives.'],
        [
          2,
          3,
          1,
          'add for seq 1, then seq 2',
          'The proxy applies number 1, and then the number that it held.',
        ],
        [4, 3, 1, 'poll', 'The kernel polls the counter. All the data that the counter announces is there.'],
      ],
    },
  ]);

  /* figure: paths */
  (function () {
    var f = $('spray'),
      svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      U = 800,
      N = 12,
      B = 3,
      A = [],
      Z = [],
      i;
    var P = [0, 4, 2, 5, 1, 0, 4, 3, 2, 5, 1, 4];
    for (i = 0; i < N; i++) {
      A.push({ p: B, s: i * 0.75, e: i * 0.75 + 3 });
      Z.push({ p: P[i], s: i * 0.25, e: i * 0.25 + (P[i] === B ? 3 : 1.2 + 0.12 * ((i * 5) % 4)) });
    }
    function pan(y0, d, t, title, sub) {
      var h = X(14, y0 + 16, title, 'tb') + X(14 + title.length * 7.8 + 14, y0 + 16, sub, 'ts'),
        j,
        x;
      h +=
        R(14, y0 + 62, 92, 56, 'dst') +
        M(60, y0 + 95, 'NIC A', 'tb') +
        R(560, y0 + 62, 92, 56, 'dst') +
        M(606, y0 + 95, 'NIC B', 'tb');
      function py(j) {
        return y0 + 36 + j * 21;
      }
      for (j = 0; j < 6; j++)
        h += PL(
          [
            [106, y0 + 90],
            [160, py(j)],
            [506, py(j)],
            [560, y0 + 90],
          ],
          j === B ? 'e w' : 'lk',
        );
      d.forEach(function (q, k) {
        var v = (t - q.s) / (q.e - q.s);
        if (v > 0 && v < 1) {
          var p = along(
            [
              [106, y0 + 90],
              [160, py(q.p)],
              [506, py(q.p)],
              [560, y0 + 90],
            ],
            v,
          );
          h += tk(p, 'pd', 17) + M(p[0], p[1] + 4, String(k), 'lnn');
        }
      });
      var got = d.map(function (q) {
          return q.e <= t;
        }),
        nx = 0;
      while (nx < N && got[nx]) nx++;
      for (j = 0; j < N; j++) {
        x = 676 + (j % 6) * 28.5;
        h +=
          '<rect x="' +
          x +
          '" y="' +
          (y0 + 62 + Math.floor(j / 6) * 30) +
          '" width="26" height="26" rx="4" class="' +
          (got[j] ? (j < nx ? 'full2' : 'part2') : 'cell') +
          '"/>' +
          M(x + 13, y0 + 79 + Math.floor(j / 6) * 30, String(j), 'ts2');
      }
      h +=
        X(676, y0 + 52, 'arrived ' + got.filter(Boolean).length + ' of 12', 'ti') +
        X(676, y0 + 142, nx < N ? 'next in order: ' + nx : 'all complete', 'ts');
      var end = Math.max.apply(
        0,
        d.map(function (q) {
          return q.e;
        }),
      );
      h += X(676, y0 + 158, t >= end ? 'time ' + end.toFixed(1) : 'time ' + Math.max(0, t).toFixed(1), 'tb');
      return h;
    }
    var was = -1;
    player(
      f,
      U * 13.2,
      function (t) {
        var u = t / U - 0.3;
        svg.innerHTML =
          pan(4, A, u, 'One QP', 'all packets have the same header, so they use one path') +
          PL(
            [
              [14, 186],
              [846, 186],
            ],
            'rule',
          ) +
          pan(192, Z, u, 'UCCL-Tran', 'each chunk selects a QP, and each QP has its own path');
        var k = u < 4.6 ? 0 : u < 11.2 ? 1 : 2;
        if (k !== was) {
          was = k;
          cap.innerHTML = [
            '<b>The same 12 chunks.</b> The top connection is on the busy path, and it cannot leave.',
            '<b>The bottom transfer is complete.</b> The top one still waits for the busy path.',
            '<b>All chunks arrived.</b> In the bottom panel, the receiver put them in order.',
          ][k];
        }
      },
      U * 3.2,
    );
  })();

  /* ECMP */
  (function () {
    var q = 1,
      f;
    function roll() {
      f = [];
      for (var n = 0; n < 8; n++) for (var i = 0; i < q; i++) f.push(Math.floor(Math.random() * 8));
      draw();
    }
    function draw() {
      var u = [0, 0, 0, 0, 0, 0, 0, 0];
      f.forEach(function (x) {
        u[x] += 1 / q;
      });
      var mx = Math.max.apply(0, u),
        h =
          '<line x1="60" x2="900" y1="150" y2="150" class="rule"/><line x1="60" x2="900" y1="110" y2="110" style="stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4"/><text x="904" y="114" class="ts">100%</text>';
      u.forEach(function (v, i) {
        var x = 80 + i * 104,
          H = Math.min(v, 3.2) * 40;
        h +=
          '<path d="M' +
          x +
          ',150 v' +
          -Math.max(H - 4, 0) +
          ' q0,-4 4,-4 h16 q4,0 4,4 v' +
          Math.max(H - 4, 0) +
          ' z" style="fill:' +
          (v > 1.001 ? 'var(--s1)' : 'var(--s2)') +
          (v ? '' : ';display:none') +
          '"/><text x="' +
          (x + 12) +
          '" text-anchor="middle" y="' +
          (150 - H - 6) +
          '" class="ti">' +
          Math.round(v * 100) +
          '%</text><text x="' +
          x +
          '" y="168" class="ts">uplink ' +
          (i + 1) +
          '</text>';
      });
      $('eSvg').innerHTML = h;
      var used =
        u.reduce(function (a, v) {
          return a + Math.min(v, 1);
        }, 0) / 8;
      out($('eOut'), [
        [
          'MOST LOADED UPLINK',
          Math.round(mx * 100) + '%',
          'of its capacity is requested',
          mx > 1.5 ? 'hst' : '',
        ],
        ['TOTAL BANDWIDTH USED', Math.round(used * 100) + '%', 'if the flows on one uplink share it'],
        [
          'TIME OF THE COLLECTIVE',
          Math.max(mx, 1).toFixed(1) + '×',
          'the slowest flow sets the end time',
          mx > 1.5 ? 'hst' : 'dst',
        ],
      ]);
    }
    seg(
      $('eQ'),
      [
        ['1', 1],
        ['4', 4],
        ['16', 16],
        ['64', 64],
      ],
      1,
      function (v) {
        q = v;
        roll();
      },
    );
    $('eRoll').onclick = roll;
    roll();
  })();

  /* quiz */

  /* Puzzles */
  const PUZZLES = [
    {
      id: 'r34',
      kind: 'mc',
      answer: '0',
      q: 'In NCCL GIN, rank 0 calls put and then flush. After flush returns, rank 0 tells rank 1 by TCP that the data is ready. What is the error?',
      options: [
        'flush gives local completion only. Rank 1 needs a signal',
        'The put must be larger than 8 bytes',
        'The TCP message must go through the same NIC as the put',
        'flush must come before put',
      ],
      read: 'Read: <a href="#patterns">How AI systems use these parts</a>',
      why: '<p>After flush, the source buffer is free. The header of NCCL says that flush does not guarantee that data has settled in remote memory. Use a remote signal and <code>waitSignal</code>.</p>',
    },
    {
      id: 'r40',
      kind: 'num',
      answer: '63',
      q: 'A job has 512 GPUs, 8 in each node. Tokens go first by RDMA to the GPU with the same local index, and then by NVLink to the target. How many RDMA peers does each GPU have?',
      fig: '<svg aria-label="Figure for puzzle 40" role="img" viewBox="0 0 960 130"><rect class="bx" height="64" rx="6" width="250" x="40" y="20"/><text class="tb" x="50" y="38">Node 0</text><rect class="acc" height="28" rx="3" width="50" x="54" y="46"/><text class="ti" text-anchor="middle" x="79" y="64">0</text><rect class="acc" height="28" rx="3" width="50" x="110" y="46"/><text class="ti" text-anchor="middle" x="135" y="64">1</text><rect class="bx2" height="28" rx="3" width="50" x="166" y="46"/><text class="ti" text-anchor="middle" x="191" y="64">...</text><rect class="acc" height="28" rx="3" width="50" x="222" y="46"/><text class="ti" text-anchor="middle" x="247" y="64">7</text><rect class="bx" height="64" rx="6" width="250" x="660" y="20"/><text class="tb" x="670" y="38">Node k</text><rect class="acc" height="28" rx="3" width="50" x="674" y="46"/><text class="ti" text-anchor="middle" x="699" y="64">0</text><rect class="acc" height="28" rx="3" width="50" x="730" y="46"/><text class="ti" text-anchor="middle" x="755" y="64">1</text><rect class="bx2" height="28" rx="3" width="50" x="786" y="46"/><text class="ti" text-anchor="middle" x="811" y="64">...</text><rect class="acc" height="28" rx="3" width="50" x="842" y="46"/><text class="ti" text-anchor="middle" x="867" y="64">7</text><path class="e a" d="M135,76 C200,124 680,124 754,76" marker-end="url(#ara)"/><text class="ts ta" x="400" y="102">RDMA: 1 to 1</text></svg>',
      tol: 0.0,
      unit: 'peers',
      read: 'Read: <a href="#patterns">How AI systems use these parts</a>',
      why: '<p>There are 512 / 8 = 64 nodes. Each GPU writes to one GPU in each other node: 63 peers. Direct sends need 512 − 8 = 504 peers.</p>',
    },
    {
      id: 'r45',
      kind: 'num',
      answer: '800',
      q: 'Four NICs each send one flow of 400 Gb/s. The ECMP hash puts the flows on the uplinks as in the figure. Each uplink has 400 Gb/s. What is the total throughput?',
      fig: '<svg aria-label="Figure for puzzle 45" role="img" viewBox="0 0 960 170"><rect class="dst" height="28" rx="3" width="110" x="60" y="14"/><text class="ti" text-anchor="middle" x="115" y="32">NIC 0</text><rect class="dst" height="28" rx="3" width="110" x="60" y="50"/><text class="ti" text-anchor="middle" x="115" y="68">NIC 1</text><rect class="dst" height="28" rx="3" width="110" x="60" y="86"/><text class="ti" text-anchor="middle" x="115" y="104">NIC 2</text><rect class="dst" height="28" rx="3" width="110" x="60" y="122"/><text class="ti" text-anchor="middle" x="115" y="140">NIC 3</text><rect class="cl" height="28" rx="3" width="130" x="640" y="14"/><text class="ti" text-anchor="middle" x="705" y="32">uplink 1</text><rect class="cl" height="28" rx="3" width="130" x="640" y="50"/><text class="ti" text-anchor="middle" x="705" y="68">uplink 2</text><rect class="cl" height="28" rx="3" width="130" x="640" y="86"/><text class="ti" text-anchor="middle" x="705" y="104">uplink 3</text><rect class="cl" height="28" rx="3" width="130" x="640" y="122"/><text class="ti" text-anchor="middle" x="705" y="140">uplink 4</text><line class="e a" marker-end="url(#ara)" x1="170" x2="638" y1="28" y2="22"/><line class="e a" marker-end="url(#ara)" x1="170" x2="638" y1="64" y2="28"/><line class="e a" marker-end="url(#ara)" x1="170" x2="638" y1="136" y2="36"/><line class="e d" marker-end="url(#ard)" x1="170" x2="638" y1="100" y2="64"/></svg>',
      tol: 5.0,
      unit: 'Gb/s',
      read: 'Read: <a href="#fabric">The fabric: what happens between the NICs</a>',
      why: '<p>Uplink 1 carries three flows, but it gives only 400 Gb/s. Uplink 2 carries one flow at 400 Gb/s. Uplinks 3 and 4 are empty. The total is 800 of 1,600 Gb/s, and three NICs get one third of their rate.</p>',
    },
    {
      id: 'r48',
      kind: 'mc',
      answer: '1',
      q: 'You move an RC program to EFA. It sends 10 token writes and then a counter update. Tests pass. In production, the receiver sometimes reads tokens that are not there. What is the correct repair?',
      options: [
        'Increase the retry count of SRD',
        'Count the arrived writes, and apply the counter only when all 10 are there',
        'Put the counter update on a second address handle',
        'Add a fence with system scope at the sender, after the counter update',
      ],
      read: 'Read: <a href="#unordered">Transports without order: SRD and MRC</a>',
      why: '<p>SRD gives no order between messages. The receiver must count or use sequence numbers. The immediate data of each write can carry the number. A fence at the sender has no effect on the network.</p>',
    },
    {
      id: 'e9',
      kind: 'mc',
      answer: '1',
      q: 'A MSCCL++ port channel uses the default host mode. How does the receiver GPU learn that the data is there?',
      options: [
        'A CPU thread at the receiver',
        'The NIC writes the semaphore in GPU memory',
        'A flag in each packet',
        'A TCP message',
      ],
      read: 'Read: <a href="#mscclpp">The host backend</a>',
      why: '<p>The signal is an RDMA atomic add. A CPU thread at the receiver is necessary only in the host-no-atomic mode.</p>',
    },
    {
      id: 'e10',
      kind: 'mc',
      answer: '2',
      q: 'You load MSCCL++ 0.9.0 in place of NCCL and call an AllReduce of 64 MiB on 2 nodes. What happens?',
      options: [
        'MSCCL++ runs a ring',
        'MSCCL++ returns an error',
        'MSCCL++ gives the call to NCCL',
        'MSCCL++ makes a new plan',
      ],
      read: 'Read: <a href="#mscclpp">Plans</a>',
      why: '<p>The default plans stop at 2 MiB. The built-in selection for several nodes is empty, so the call goes to NCCL.</p>',
    },
    {
      id: 'e11',
      kind: 'mc',
      answer: '2',
      q: 'You set NCCL_NET_PLUGIN to UCCL. What changes in a hierarchical AllReduce?',
      options: [
        'The algorithm',
        'The kernel',
        'The paths of the chunks in the network',
        'The number of channels',
      ],
      read: 'Read: <a href="#tran">UCCL-Tran</a>',
      why: '<p>The plugin is below the proxy. The algorithm, the kernels, and the channels stay the same.</p>',
    },
    {
      id: 'e12',
      kind: 'num',
      answer: '16384',
      q: 'UCCL-Tran sends 1 GiB with the default chunk size. How many chunks does it make?',
      tol: 0.0,
      unit: 'chunks',
      read: 'Read: <a href="#tran">UCCL-Tran</a>',
      why: '<p>1 GiB / 64 KiB = 16,384 chunks.</p>',
    },
    {
      id: 'e13',
      kind: 'mc',
      answer: '3',
      q: 'Why does UCCL-EP put a 4-bit number in the immediate value on EFA?',
      options: [
        'To find lost packets',
        'To select a path',
        'To encrypt the data',
        'To apply counters in the correct order on a NIC without order',
      ],
      read: 'Read: <a href="#ep">UCCL-EP</a>',
      why: '<p>A counter must not change before the data that it announces. EFA has no order, so the receiver proxy uses the number.</p>',
    },
  ];
  (function () {
    const KEY = 'nccl-internals-7-beyond-nccl-mscclpp-uccl:puzzles';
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
