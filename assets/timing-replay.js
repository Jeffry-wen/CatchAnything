/* All views come from the same encoded frame, including when the viewer seeks. */
(() => {
  const root = document.getElementById('speed-replay');
  const get = selector => root.querySelector(selector);
  const video = get('.replay-master');
  const seek = get('.replay-seek');
  const toggle = get('.replay-toggle');
  const expand = get('.replay-expand');
  const screen = get('.replay-screen');
  const choices = get('.replay-choices');
  const controls = get('.replay-controls');
  const clock = get('.replay-time');
  const seconds = t => t.toFixed(2) + ' s';
  const percent = v => (v * 100).toFixed(2) + '%';
  const previewsEnabled = () => document.getElementById('autoplay-toggle').getAttribute('aria-pressed') === 'true';
  let current, lanes, visible = false, paused = !previewsEnabled(), scrubbing = false;
  let automatic = true, userStarted = false, pendingTime = null, rotation = [], finished = false;

  function outputCount(times, us) {
    let left = 0, right = times.length;
    while (left < right) {
      const mid = (left + right) >>> 1;
      if (times[mid] <= us) left = mid + 1;
      else right = mid;
    }
    return left;
  }

  function showFrame(image, time) {
    if (!current || (image === video && (video.readyState < 2 || video.seeking))) return;
    const width = (image.videoWidth || image.naturalWidth) / lanes.length;
    const height = image.videoHeight || image.naturalHeight;
    if (!width || !height) return;
    // Quantize to the same timestamp used to render the encoded panels.
    const tick = Math.min(current.frames - 1, Math.floor(time * current.rate + 0.001));
    const us = Math.floor(tick * 1e6 / current.rate);
    lanes.forEach((lane, i) => {
      const count = i ? outputCount(lane.track.completionUs, us) : tick + 1;
      const complete = i ? us >= Math.round(lane.track.seconds * 1e6) : count === current.frames;
      lane.ctx.drawImage(image, i * width, 0, width, height, 0, 0, lane.ctx.canvas.width, lane.ctx.canvas.height);
      lane.el.classList.toggle('complete', complete);
      lane.bar.style.transform = 'scaleX(' + count / current.frames + ')';
      lane.count.textContent = count + ' / ' + current.frames;
      lane.state.textContent = complete ? 'Complete' : !i ? 'Playback' : count === 0 ? 'Initializing' :
        count === current.frames ? 'Finishing' : 'Tracking';
    });
    if (!scrubbing) seek.value = time;
    clock.textContent = seconds(time);
    seek.style.setProperty('--progress', (time / 12 * 100) + '%');
    seek.setAttribute('aria-valuetext', seconds(time));
  }

  function showPlayback(playing) {
    controls.classList.toggle('playing', playing);
    toggle.title = playing ? 'Pause replay' : 'Play replay';
    toggle.setAttribute('aria-label', toggle.title);
  }

  function sync() {
    if (!current) return;
    const canPlay = !paused && !document.hidden && visible && !scrubbing && !document.querySelector('dialog[open]');
    if (!canPlay) {
      video.pause();
      return;
    }
    if (!video.paused) return;
    attachVideo();
    video.muted = true;
    video.play().catch(err => {
      if (err.name !== 'AbortError') showPlayback(false);
    });
  }

  function renderInfo(item) {
    const paired = item.tracks.length === 2;
    get('.replay-caption').textContent = paired
      ? 'Same 360 frames, one clock. Recorded RTX 5090 timings include initialization.'
      : '300 frames at 25 FPS. The single RTX 5090 run includes initialization and the final wait.';
    get('.replay-info').innerHTML = paired
      ? '<p>Both systems track the same LaSOT clip from the same description. The browser replays their recorded predictions alongside a 30 FPS reference.</p>' +
        '<table><thead><tr><th>Deployment</th><th>Time to frame 360</th><th>Clip mean IoU</th><th>Sequence AUC</th></tr></thead><tbody>' +
        item.tracks.map((t,i) => '<tr><td>' + (i ? '2 GPUs · TensorRT' : '1 GPU') + '</td><td>' + seconds(t.seconds) + '</td><td>' +
          percent(t.clipMeanIoU) + '</td><td>' + percent(t.sequenceAUC) + '</td></tr>').join('') +
        '</tbody></table><p>Timing starts at initialization and ends when frame 360 is ready. It excludes model loading, warm-up, video preparation and the final wait at the end of the sequence. Mean IoU covers the displayed clip. AUC covers the full sequence. The two deployments also use different catch-up settings.</p>'
      : '<p>Recorded on a single RTX 5090. The last prediction arrives at 4.18 s, and the run finishes at 4.24 s. Model loading, warm-up and video preparation are excluded. This clip has no ground-truth boxes or dual-GPU recording.</p>' +
        '<p>Excerpt from <a href="https://commons.wikimedia.org/wiki/File:Combat_juggling_Berlin-2011.webm">Combat juggling Berlin-2011</a> by Luke Burrage, <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>. The replay adds tracking boxes and timing information.</p>';
    get('.replay-info').insertAdjacentHTML('beforeend','<a href="assets/data/timing-replays.json">Recorded frame timings (JSON)</a>');
  }

  function choose(item) {
    if (current === item) return;
    video.pause();
    if (video.hasAttribute('src')) {
      video.removeAttribute('src');
      video.load();
    }
    current = item;
    finished = false;
    pendingTime = null;
    scrubbing = false;
    get('.replay-error').hidden = true;
    clock.textContent = seconds(0);
    seek.value = 0;
    seek.style.setProperty('--progress', '0%');
    const runs = [null, ...item.tracks];
    const paired = runs.length === 3;
    [...choices.children].forEach(btn => btn.setAttribute('aria-pressed', btn.dataset.scene === item.id));
    get('#replay-best').textContent = item.tracks.at(-1).seconds.toFixed(2) + ' seconds';
    get('.replay-query').textContent = '“' + item.query + '”';
    get('.replay-summary summary').textContent = paired ? 'Timing & accuracy' : 'Timing & source';
    get('.replay-source').textContent = paired ? 'LaSOT · ' + item.sequence : 'In the wild';
    get('.replay-lanes').style.setProperty('--lanes', runs.length);
    const labels = [item.rate + ' FPS playback', 'Single GPU', 'Dual GPU · TensorRT'];
    get('.replay-lanes').innerHTML = runs.map((t,i) =>
      '<div class="replay-lane"><div class="lane-heading"><strong>' + labels[i] + '</strong>' +
      '<span>' + (i ? t.seconds.toFixed(2) : '12.00') + '<small> s</small></span></div>' +
      '<div class="lane-frame"><canvas width="' + (paired ? 640 : 960) + '" height="' + (paired ? 360 : 540) +
      '" role="img" aria-label="' + item.label + ', ' + labels[i] + '"></canvas></div>' +
      '<div class="lane-readout"><div class="lane-meter"><div></div></div>' +
      '<div class="lane-stats"><span></span><span></span></div></div></div>').join('');
    lanes = [...root.querySelectorAll('.replay-lane')].map((el,i) => ({
      el, track:runs[i], ctx:el.querySelector('canvas').getContext('2d',{alpha:false}),
      count:el.querySelector('.lane-stats span:first-child'), state:el.querySelector('.lane-stats span:last-child'),
      bar:el.querySelector('.lane-meter div')
    }));
    renderInfo(item);
    const poster = new Image();
    poster.onload = () => {
      if (current === item && video.readyState < 2 && pendingTime === null) showFrame(poster, 2);
    };
    poster.src = 'assets/posters/replay-' + item.id + '.jpg';
    sync();
  }

  // A paused preview uses the poster until playback or seeking actually starts.
  function attachVideo() {
    if (video.hasAttribute('src')) return;
    video.preload = 'auto';
    video.src = 'assets/videos/replay-' + current.id + '.mp4';
  }

  function go(t) {
    if (video.readyState < 1) {
      pendingTime = t;
      attachVideo();
    } else video.currentTime = t;
  }
  function frameAt(time) {
    if (video.readyState >= 2 && !video.seeking) showFrame(video, time);
  }
  if ('requestVideoFrameCallback' in video) {
    const update = (_, meta) => {
      frameAt(meta.mediaTime);
      video.requestVideoFrameCallback(update);
    };
    video.requestVideoFrameCallback(update);
  } else {
    video.addEventListener('timeupdate', () => frameAt(video.currentTime));
  }
  video.onloadedmetadata = () => {
    if (pendingTime !== null) {
      video.currentTime = pendingTime;
      pendingTime = null;
    }
  };
  video.onloadeddata = video.onseeked = () => frameAt(video.currentTime);
  video.onplay = () => { finished = false; showPlayback(true); };
  video.onpause = () => showPlayback(false);
  video.onerror = () => {
    if (!video.hasAttribute('src')) return;
    get('.replay-error').hidden = false;
    showPlayback(false);
  };
  video.onended = () => {
    frameAt(12);
    if (automatic && !userStarted && !scrubbing && rotation.includes(current)) {
      choose(rotation[(rotation.indexOf(current) + 1) % rotation.length]);
    } else {
      finished = !paused && !scrubbing;
      paused = true;
      showPlayback(false);
    }
  };
  toggle.onclick = () => {
    userStarted = true;
    paused = !video.paused;
    if (!paused && video.ended) go(0);
    else if (!paused && video.readyState === 0 && +seek.value === 2) go(2);
    sync();
  };
  get('.replay-reset').onclick = () => {
    userStarted = true; paused = false; go(0); sync();
  };
  seek.oninput = () => {
    scrubbing = true; userStarted = true; finished = false;
    video.pause();
    go(+seek.value);
    clock.textContent = seconds(+seek.value);
  };
  seek.onchange = seek.onpointercancel = () => { scrubbing = false; sync(); };
  expand.hidden = !screen.requestFullscreen || !document.fullscreenEnabled;
  expand.onclick = () => (document.fullscreenElement ? document.exitFullscreen() : screen.requestFullscreen()).catch(()=>{});
  document.addEventListener('fullscreenchange', () => {
    expand.title = document.fullscreenElement ? 'Exit full screen' : 'Enter full screen';
    expand.setAttribute('aria-label', expand.title);
  });
  document.addEventListener('visibilitychange', sync);
  document.addEventListener('previews-updated', () => {
    if (automatic !== previewsEnabled()) { automatic = previewsEnabled(); paused = !automatic; }
    sync();
  });
  fetch('assets/data/timing-replays.json').then(r=>r.json()).then(items=>{
    rotation = items.filter(item => item.tracks.length === 2);
    for (const item of items) {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.scene = item.id;
      const thumb = document.createElement('span');
      thumb.style.backgroundImage = 'url("assets/posters/replay-' + item.id + '.jpg")';
      thumb.style.backgroundSize = ((item.tracks.length+1)*100) + '% 100%';
      button.append(thumb, item.label);
      button.onclick = () => {
        userStarted = true;
        if (finished) paused = false;
        if (current === item) { paused = false; go(0); sync(); return; }
        choose(item);
      };
      choices.append(button);
    }
    automatic = previewsEnabled();
    paused = !automatic;
    root.hidden = false;
    choose(items[0]);
    new IntersectionObserver(([entry])=>{
      visible = entry.intersectionRatio >= 0.22;
      sync();
    },{threshold:[0,.22]}).observe(screen);
  }).catch(error => console.error('Timing replay unavailable',error));
})();
