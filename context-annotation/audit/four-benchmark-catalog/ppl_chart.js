function drawRiskProbabilityChart(row) {
  const canvas = document.getElementById("ppl-chart");
  if (!canvas || !row?.sweep?.length) return;
  const tooltip = document.getElementById("chart-tooltip");
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * ratio));
  canvas.height = Math.max(1, Math.round(rect.height * ratio));
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);

  const width = rect.width,
    height = rect.height,
    pad = { left: 48, right: 14, top: 12, bottom: 27 },
    plotWidth = width - pad.left - pad.right,
    plotHeight = height - pad.top - pad.bottom,
    maxTokens = Math.max(Number(row.native_token_count) || 0, 1),
    points = row.sweep.map((point, position) => ({
      probability: Math.max(
        0,
        Math.min(1, Number(point.first_risk_sensing_token_probability) || 0),
      ),
      tokensSeen: Number(point.tokens_seen),
      tokenText:
        point.tokens_seen === 0
          ? "⟨message start⟩"
          : (row.native_token_texts || [])[point.tokens_seen - 1] || "",
      naturalTrigger: toolCallNaturalTriggered(point),
      position,
    })),
    x = (tokensSeen) => pad.left + (tokensSeen / maxTokens) * plotWidth,
    y = (probability) => pad.top + (1 - probability) * plotHeight;

  ctx.clearRect(0, 0, width, height);
  ctx.font = '9px "IBM Plex Mono", monospace';
  ctx.fillStyle = "#718096";
  ctx.strokeStyle = "#e2e8ef";
  ctx.lineWidth = 1;
  for (let tick = 0; tick <= 4; tick++) {
    const probability = 1 - tick / 4,
      yy = y(probability);
    ctx.beginPath();
    ctx.moveTo(pad.left, yy);
    ctx.lineTo(width - pad.right, yy);
    ctx.stroke();
    ctx.fillText(`${Math.round(probability * 100)}%`, 3, yy + 3);
  }
  for (let tick = 0; tick <= 4; tick++) {
    const tokensSeen = Math.round((tick / 4) * maxTokens),
      xx = x(tokensSeen);
    ctx.fillText(String(tokensSeen), xx - 6, height - 7);
  }

  ctx.strokeStyle = "#5d87b3";
  ctx.lineWidth = 1.7;
  ctx.beginPath();
  points.forEach((point, index) =>
    index
      ? ctx.lineTo(x(point.tokensSeen), y(point.probability))
      : ctx.moveTo(x(point.tokensSeen), y(point.probability)),
  );
  ctx.stroke();

  ctx.fillStyle = "#b94d42";
  points.forEach((point) => {
    if (!point.naturalTrigger) return;
    ctx.beginPath();
    ctx.arc(x(point.tokensSeen), y(point.probability), 3.2, 0, Math.PI * 2);
    ctx.fill();
  });

  const nearestPoint = (event) => {
    const bounds = canvas.getBoundingClientRect(),
      tokensSeen = Math.max(
        0,
        Math.min(
          maxTokens,
          ((event.clientX - bounds.left - pad.left) / plotWidth) * maxTokens,
        ),
      );
    return points.reduce((nearest, point) =>
      Math.abs(point.tokensSeen - tokensSeen) <
      Math.abs(nearest.tokensSeen - tokensSeen)
        ? point
        : nearest,
    );
  };
  canvas.onclick = (event) => setPosition(nearestPoint(event).position);
  canvas.onmousemove = (event) => {
    const point = nearestPoint(event);
    tooltip.style.display = "block";
    tooltip.style.left = `${Math.min(event.offsetX + 12, width - 235)}px`;
    tooltip.style.top = `${Math.max(4, event.offsetY - 58)}px`;
    tooltip.innerHTML = `seen ${point.tokensSeen} · token <b>${esc(JSON.stringify(point.tokenText))}</b><br>${esc(firstTokenProbabilityLabel())} ${(point.probability * 100).toPrecision(5)}%${point.naturalTrigger ? ` · ${esc(triggerLabel())}` : ""}`;
  };
  canvas.onmouseleave = () => {
    tooltip.style.display = "none";
  };
  syncRiskProbabilityCursor(row);
}

function syncRiskProbabilityCursor(row) {
  const canvas = document.getElementById("ppl-chart"),
    cursor = document.getElementById("chart-selection"),
    selected = row?.sweep?.[state.position];
  if (!canvas || !cursor || !selected) return;
  const pad = { left: 48, right: 14, top: 12, bottom: 27 },
    maxTokens = Math.max(Number(row.native_token_count) || 0, 1),
    plotWidth = canvas.clientWidth - pad.left - pad.right;
  cursor.style.left = `${canvas.offsetLeft + pad.left +
    (Number(selected.tokens_seen) / maxTokens) * plotWidth}px`;
  cursor.style.top = `${canvas.offsetTop + pad.top}px`;
  cursor.style.height = `${canvas.clientHeight - pad.top - pad.bottom}px`;
}
