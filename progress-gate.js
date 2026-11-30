/* Progress gate: decides who sees the progress bars and step counts.
   Visitors: never (unless VISITORS_SEE_PROGRESS is flipped below).
   Owner: a browser that once opened any page with ?owner=1 (undo with ?owner=0). The owner sees the bars,
   plus a small box with a switch to preview the visitor view. Nothing here is sent anywhere. */
(function () {
  var VISITORS_SEE_PROGRESS = false; // flip to true to show the bars to everyone again
  var HIDE = '.overall,.track,[data-count],[data-allcount],.prog,.chip.prog,.scount,.donebadge,.dbar';

  var P = Storage.prototype, get = P.getItem, set = P.setItem, del = P.removeItem, ls = null;
  try { ls = window.localStorage; } catch (e) {}
  var read = function (k) { try { return get.call(ls, k); } catch (e) { return null; } };
  var write = function (k, v) { try { v === null ? del.call(ls, k) : set.call(ls, k, v); } catch (e) {} };

  var q = new URLSearchParams(location.search).get('owner');
  if (q === '1') write('pg:owner', '1');
  if (q === '0') write('pg:owner', null);
  var owner = read('pg:owner') === '1';
  var show = owner ? read('pg:show') !== 'off' : VISITORS_SEE_PROGRESS;

  if (!show) {
    var st = document.createElement('style');
    st.textContent = HIDE + '{display:none!important}';
    document.head.appendChild(st);
    // The owner's preview is a fresh visitor's page: saved ticks are neither read nor overwritten.
    if (owner) {
      var mine = function (s, k) { return s !== ls || String(k).slice(0, 3) === 'pg:'; };
      P.getItem = function (k) { return mine(this, k) ? get.call(this, k) : null; };
      P.setItem = function (k, v) { if (mine(this, k)) set.call(this, k, v); };
      P.removeItem = function (k) { if (mine(this, k)) del.call(this, k); };
    }
  }
  if (!show || owner) document.addEventListener('DOMContentLoaded', function () {
    if (!show) [].forEach.call(document.querySelectorAll('[data-count]'), function (e) {
      // drop the "·" that joined the hidden count to its neighbour
      var a = e.previousSibling, b = e.nextSibling;
      if (a && a.nodeType === 3) a.nodeValue = a.nodeValue.replace(/\s*·\s*$/, '');
      if (b && b.nodeType === 3) b.nodeValue = b.nodeValue.replace(/^\s*·\s*/, '');
    });
    if (!owner) return;
    var box = document.createElement('div');
    box.setAttribute('style', 'position:fixed;right:12px;bottom:12px;z-index:2147483000;max-width:250px;padding:10px 12px;border-radius:10px;background:#1b1b1b;color:#f4f4f4;font:12px/1.45 system-ui,sans-serif;box-shadow:0 4px 18px rgba(0,0,0,.3)');
    box.innerHTML = '<b style="display:block;margin-bottom:2px"></b><span style="display:block;opacity:.75;margin-bottom:8px">Only you see this box. Visitors never see progress bars or this switch.</span><button type="button" style="font:inherit;padding:4px 10px;border-radius:6px;border:1px solid #777;background:#333;color:#fff;cursor:pointer"></button>';
    box.firstChild.textContent = show ? 'Progress bars: shown' : 'Progress bars: hidden (visitor view)';
    var btn = box.lastChild;
    btn.textContent = show ? 'Preview visitor view' : 'Show my progress';
    btn.addEventListener('click', function () { write('pg:show', show ? 'off' : null); location.reload(); });
    document.body.appendChild(box);
  });
})();
