import { ref } from 'vue'

export type ThemeMode = 'light' | 'dark'

const THEME_KEY = 'talkmate.theme.v1'

function readTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_KEY)
    if (saved === 'light' || saved === 'dark') return saved
  } catch {
    // 忽略存储读取异常。
  }
  return 'light'
}

export function useTheme() {
  const theme = ref<ThemeMode>(readTheme())

  function toggleTheme(): void {
    theme.value = theme.value === 'dark' ? 'light' : 'dark'
    try {
      localStorage.setItem(THEME_KEY, theme.value)
    } catch {
      // 忽略存储写入异常。
    }
  }

  return { theme, toggleTheme }
}
