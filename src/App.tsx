import { HashRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import { CorpusProvider } from './context/CorpusContext';
import { Layout } from './components/layout/Layout';
import { OverviewPage } from './pages/OverviewPage';
import { PaperDetailPage } from './pages/PaperDetailPage';
import { StudioPage } from './pages/StudioPage';
import { MatrixPage } from './pages/MatrixPage';

export function AppRoutes() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/paper/:id" element={<PaperDetailPage />} />
        <Route path="/studio" element={<StudioPage />} />
        <Route path="/matrix" element={<MatrixPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  );
}

export function App() {
  return (
    <ThemeProvider>
      <CorpusProvider>
        <HashRouter>
          <AppRoutes />
        </HashRouter>
      </CorpusProvider>
    </ThemeProvider>
  );
}

export default App;
