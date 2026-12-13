import { visualizer } from 'rollup-plugin-visualizer'
import { build } from 'vite'

const reportFile = 'bundle-report.html'

await build({
  plugins: [visualizer({ filename: reportFile, gzipSize: true, brotliSize: true })],
})

console.log(`打包分析报告已生成：${reportFile}`)
