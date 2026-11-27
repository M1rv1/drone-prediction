const colorStops = [
  { offset: 0, color: '#B8DFC5' },
  { offset: 0.25, color: '#F4DFA0' },
  { offset: 0.5, color: '#F3AB77' },
  { offset: 0.75, color: '#E87865' },
  { offset: 1, color: '#B8444B' },
]

export function getHeatmapColor(probability: number): string {
  const value = Math.max(0, Math.min(1, probability))
  const upperIndex = colorStops.findIndex(stop => stop.offset >= value)
  const upper = colorStops[Math.max(upperIndex, 0)]
  const lower = colorStops[Math.max(upperIndex - 1, 0)]
  const fraction = upper.offset === lower.offset
    ? 0
    : (value - lower.offset) / (upper.offset - lower.offset)

  const channels = [1, 3, 5].map(index => {
    const lowerChannel = Number.parseInt(lower.color.slice(index, index + 2), 16)
    const upperChannel = Number.parseInt(upper.color.slice(index, index + 2), 16)
    return Math.round(lowerChannel + (upperChannel - lowerChannel) * fraction)
      .toString(16)
      .padStart(2, '0')
  })

  return `#${channels.join('')}`
}
