// The medaxis theme. `astryx experimental theme editor` wrote this file once and never changes it again.
// The checked settings live in medaxis.settings.json and the generated medaxis.settings.ts;
// change them with `astryx experimental theme editor set medaxis ...`. Add your own changes below: they win over the settings.
import {defineTheme} from '@astryxdesign/core/theme';
import {medaxisSettings} from './medaxis.settings';

export const medaxisTheme = defineTheme({
  extends: medaxisSettings,
  name: 'medaxis',
  tokens: {
    '--color-background-body': ['#F6F8FC', '#090B10'],
    '--color-background-surface': ['#FFFFFF', '#11141C'],
    '--color-background-card': ['#FFFFFF', '#141822'],
    '--color-background-popover': ['#FFFFFF', '#181C26'],
    '--color-background-muted': ['#EEF2F8', '#15181C'],
    '--color-border': [
      'rgba(15, 23, 42, 0.12)',
      'rgba(255, 255, 255, 0.14)',
    ],
    '--color-accent': ['#2563EB', '#4C8DF6'],
    '--color-accent-muted': ['#DBEAFE', '#10428F'],
    '--color-on-accent': ['#FFFFFF', '#0B0D11'],
    '--color-text-accent': ['#1D4ED8', '#A6C8FF'],
    '--color-icon-accent': ['#2563EB', '#A6C8FF'],
    '--color-text-secondary': ['#475569', '#9B9EA3'],
    '--color-icon-secondary': ['#475569', '#9B9EA3'],
    '--focus-outline-color': ['#2563EB', '#4C8DF6'],
    '--font-family-code': "'JetBrains Mono', ui-monospace, monospace",
  },
  components: {
    'side-nav': {
      base: {
        backgroundColor: 'light-dark(#F0F4FA, #12141A)',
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
        backgroundColor: 'light-dark(#F6F8FC, #090B10)',
        backgroundImage:
          'radial-gradient(56% 50% at 50% 48%, light-dark(rgba(37, 99, 235, 0.08), rgba(36, 68, 168, 0.36)) 0%, light-dark(rgba(37, 99, 235, 0.03), rgba(20, 38, 102, 0.17)) 42%, light-dark(rgba(246, 248, 252, 0), rgba(9, 11, 16, 0)) 76%)',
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
        border:
          '1px solid light-dark(rgba(15, 23, 42, 0.14), rgba(255, 255, 255, 0.14))',
      },
      'isPressed:true': {
        backgroundColor:
          'light-dark(rgba(37, 99, 235, 0.12), rgba(76, 141, 246, 0.24))',
        borderColor: 'light-dark(#2563EB, #4C8DF6)',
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
