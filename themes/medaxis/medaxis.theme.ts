// The medaxis theme. `astryx experimental theme editor` wrote this file once and never changes it again.
// The checked settings live in medaxis.settings.json and the generated medaxis.settings.ts;
// change them with `astryx experimental theme editor set medaxis ...`. Add your own changes below: they win over the settings.
import {defineTheme} from '@astryxdesign/core/theme';
import {medaxisSettings} from './medaxis.settings';

export const medaxisTheme = defineTheme({
  extends: medaxisSettings,
  name: 'medaxis',
  tokens: {
    '--color-background-body': ['#090B10', '#090B10'],
    '--color-background-surface': ['#11141C', '#11141C'],
    '--color-background-card': ['#141822', '#141822'],
    '--color-background-popover': ['#181C26', '#181C26'],
    '--color-border': ['rgba(255, 255, 255, 0.14)', 'rgba(255, 255, 255, 0.14)'],
    '--font-family-code': "'JetBrains Mono', ui-monospace, monospace",
  },
  components: {
    'side-nav': {
      base: {
        transition:
          'width 240ms cubic-bezier(0.22, 1, 0.36, 1), min-width 240ms cubic-bezier(0.22, 1, 0.36, 1)',
        willChange: 'width',
      },
    },
    'app-shell-sidenav': {
      base: {
        transition:
          'width 240ms cubic-bezier(0.22, 1, 0.36, 1), flex-basis 240ms cubic-bezier(0.22, 1, 0.36, 1)',
        willChange: 'width',
      },
    },
    'layout': {
      base: {
        backgroundColor: '#090B10',
        backgroundImage:
          'radial-gradient(56% 50% at 50% 48%, rgba(36, 68, 168, 0.36) 0%, rgba(20, 38, 102, 0.17) 42%, rgba(9, 11, 16, 0) 76%)',
        backgroundAttachment: 'fixed',
      },
    },
    'text-input': {
      base: {
        borderRadius: '12px',
      },
    },
    'toggle-button': {
      base: {
        borderRadius: '9999px',
        border: '1px solid rgba(255, 255, 255, 0.14)',
      },
      'isPressed:true': {
        backgroundColor: 'rgba(76, 141, 246, 0.24)',
        borderColor: '#4C8DF6',
      },
    },
    'chat-message-bubble': {
      base: {
        fontSize: '1rem',
        lineHeight: '1.65',
      },
    },
    'markdown': {
      base: {
        fontSize: '1rem',
        lineHeight: '1.65',
      },
    },
  },
});
