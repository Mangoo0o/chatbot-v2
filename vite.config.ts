import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {defineConfig, type Plugin} from 'vite';
import react from '@vitejs/plugin-react';

function hashFileShort(filePath: string): string {
  if (!fs.existsSync(filePath)) {
    return String(Date.now());
  }
  return crypto
    .createHash('sha256')
    .update(fs.readFileSync(filePath))
    .digest('hex')
    .slice(0, 10);
}

function syncFastApiOutput(): Plugin {
  return {
    name: 'sync-fastapi-output',
    closeBundle() {
      const rootDir = process.cwd();
      const distDir = path.join(rootDir, 'dist');
      const staticDir = path.join(rootDir, 'static');
      const templatesDir = path.join(rootDir, 'templates');

      if (!fs.existsSync(distDir)) {
        return;
      }

      fs.mkdirSync(staticDir, {recursive: true});
      fs.mkdirSync(templatesDir, {recursive: true});

      const distAssetsDir = path.join(distDir, 'assets');
      if (fs.existsSync(distAssetsDir)) {
        for (const file of fs.readdirSync(distAssetsDir)) {
          const srcFile = path.join(distAssetsDir, file);
          const destFile = path.join(staticDir, file);
          fs.copyFileSync(srcFile, destFile);
        }
      }

      const distStaticDir = path.join(distDir, 'static');
      if (fs.existsSync(distStaticDir)) {
        for (const file of fs.readdirSync(distStaticDir)) {
          const srcFile = path.join(distStaticDir, file);
          const destFile = path.join(staticDir, file);
          fs.copyFileSync(srcFile, destFile);
        }
      }

      const distHtmlPath = path.join(distDir, 'index.html');
      if (fs.existsSync(distHtmlPath)) {
        const jsVer = hashFileShort(path.join(staticDir, 'app.js'));
        const cssVer = hashFileShort(path.join(staticDir, 'app.css'));
        const rawHtml = fs.readFileSync(distHtmlPath, 'utf8');
        const fastApiHtml = rawHtml
          .replace(/\/assets\//g, '/static/')
          .replace(/\.\/assets\//g, '/static/')
          .replace(/\/static\/app\.js(?:\?v=[a-z0-9]+)?/g, `/static/app.js?v=${jsVer}`)
          .replace(/\/static\/app\.css(?:\?v=[a-z0-9]+)?/g, `/static/app.css?v=${cssVer}`);
        fs.writeFileSync(path.join(templatesDir, 'index.html'), fastApiHtml, 'utf8');
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), syncFastApiOutput()],
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
    watch: {
      ignored: [
        '**/.taste-skill/**',
        '**/.agents/**',
        '**/.impeccable/**',
        '**/static/**',
        '**/templates/**',
        '**/dist/**',
        '**/sheets/**',
      ],
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    cssCodeSplit: false,
    rollupOptions: {
      output: {
        entryFileNames: 'assets/app.js',
        chunkFileNames: 'assets/[name].js',
        assetFileNames: assetInfo => {
          if (assetInfo.name && assetInfo.name.endsWith('.css')) {
            return 'assets/app.css';
          }
          return 'assets/[name][extname]';
        },
      },
    },
  },
});
