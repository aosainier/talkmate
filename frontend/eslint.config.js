import js from '@eslint/js'
import prettier from 'eslint-config-prettier/flat'
import vue from 'eslint-plugin-vue'
import globals from 'globals'
import tseslint from 'typescript-eslint'

export default [
  { ignores: ['dist/', 'demo/dist/', '.husky/_/', 'tests/unit/coverage/', 'tests/e2e/reports/'] },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  ...vue.configs['flat/recommended'],
  {
    files: ['src/**/*.{js,ts,vue}', 'demo/*.js', 'tests/**/*.{js,ts}'],
    languageOptions: { globals: globals.browser },
  },
  {
    files: ['**/*.vue'],
    languageOptions: { parserOptions: { parser: tseslint.parser } },
  },
  {
    files: ['scripts/**/*.mjs', '*.config.js'],
    languageOptions: { globals: globals.nodeBuiltin },
  },
  // Keep the existing route entry filename.
  {
    files: ['src/views/talkmate/index.vue'],
    rules: { 'vue/multi-word-component-names': ['error', { ignores: ['index'] }] },
  },
  prettier,
]
