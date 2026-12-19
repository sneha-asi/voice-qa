import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes, Navigate } from "react-router-dom";
import { GoogleOAuthProvider } from "@react-oauth/google";
import { cn } from "@/lib/utils";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { AuthProvider, useAuth } from "@/context/AuthContext";
import { SidebarProvider, useSidebar } from "@/context/SidebarContext";
import { ThemeProvider } from "@/context/ThemeContext";
import { AppSidebar } from "@/components/AppSidebar";
import SignIn from "@/pages/SignIn";
import Optimize from "@/pages/Optimize";
import Dashboard from "@/pages/Dashboard";
import Studio from "@/pages/Studio";
import Costs from "@/pages/Costs";
import Review from "@/pages/Review";
import Runs from "@/pages/Runs";
import RunDetail from "@/pages/RunDetail";
import EvaluationDetail from "@/pages/EvaluationDetail";
import Agents from "@/pages/Agents";
import LiveRoom from "@/pages/LiveRoom";
import Settings from "@/pages/Settings";
import NotFound from "@/pages/NotFound";

const GOOGLE_CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID || "";

const queryClient = new QueryClient();

function AppLayoutInner({ children }: { children: React.ReactNode }) {
  const { collapsed } = useSidebar();
  return (
    <div className="flex min-h-screen w-full">
      <AppSidebar />
      <main
        className={cn(
          "flex-1 min-h-screen transition-all duration-200",
          collapsed ? "ml-16" : "ml-[260px]",
        )}
      >
        {children}
      </main>
    </div>
  );
}

function AppLayout({ children }: { children: React.ReactNode }) {
  return (
    <SidebarProvider>
      <AppLayoutInner>{children}</AppLayoutInner>
    </SidebarProvider>
  );
}

function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { isAuthenticated, isLoading } = useAuth();

  if (isLoading) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <div className="w-8 h-8 border-2 border-primary border-t-transparent rounded-full animate-spin" />
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to="/signin" replace />;
  }

  return <>{children}</>;
}

function AppRoutes() {
  return (
    <Routes>
      {/* Public routes */}
      <Route path="/" element={<Navigate to="/costs" replace />} />
      <Route path="/signin" element={<SignIn />} />

      {/* Protected routes — only what's working and useful */}
      <Route
        path="/studio"
        element={
          <ProtectedRoute>
            <AppLayout>
              <Studio />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/optimize"
        element={
          <ProtectedRoute>
            <AppLayout>
              <Optimize />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/dashboard"
        element={
          <ProtectedRoute>
            <AppLayout>
              <Dashboard />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/costs"
        element={
          <ProtectedRoute>
            <AppLayout>
              <Costs />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/review"
        element={
          <ProtectedRoute>
            <AppLayout>
              <Review />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/agents"
        element={
          <ProtectedRoute>
            <AppLayout>
              <Agents />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/runs"
        element={
          <ProtectedRoute>
            <AppLayout>
              <Runs />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/runs/:runId"
        element={
          <ProtectedRoute>
            <AppLayout>
              <RunDetail />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/runs/:runId/evaluation"
        element={
          <ProtectedRoute>
            <AppLayout>
              <EvaluationDetail />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/runs/:runId/live"
        element={
          <ProtectedRoute>
            <AppLayout>
              <LiveRoom />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      <Route
        path="/settings"
        element={
          <ProtectedRoute>
            <AppLayout>
              <Settings />
            </AppLayout>
          </ProtectedRoute>
        }
      />
      {/* Redirects for old paths */}
      <Route path="/pipeline" element={<Navigate to="/optimize" replace />} />
      <Route path="/test-cases" element={<Navigate to="/optimize" replace />} />
      <Route path="/results" element={<Navigate to="/dashboard" replace />} />
      <Route path="*" element={<NotFound />} />
    </Routes>
  );
}

function AuthShell({ children }: { children: React.ReactNode }) {
  if (!GOOGLE_CLIENT_ID && import.meta.env.VITE_LOCAL_DEMO === "true") return <>{children}</>;
  return <GoogleOAuthProvider clientId={GOOGLE_CLIENT_ID}>{children}</GoogleOAuthProvider>;
}

const App = () => (
  <AuthShell>
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <AuthProvider>
          <TooltipProvider>
            <Sonner />
            <BrowserRouter>
              <AppRoutes />
            </BrowserRouter>
          </TooltipProvider>
        </AuthProvider>
      </ThemeProvider>
    </QueryClientProvider>
  </AuthShell>
);

export default App;
