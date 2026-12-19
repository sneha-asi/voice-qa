import { GoogleLogin } from "@react-oauth/google";
import { useNavigate } from "react-router-dom";
import { useAuth } from "@/context/AuthContext";
import { useEffect } from "react";

export default function SignIn() {
  const { login, isAuthenticated } = useAuth();
  const navigate = useNavigate();

  useEffect(() => {
    if (isAuthenticated) navigate("/optimize", { replace: true });
  }, [isAuthenticated, navigate]);

  return (
    <div className="min-h-screen bg-background flex items-center justify-center px-4">
      {/* Background grid */}
      <div
        className="fixed inset-0 pointer-events-none"
        style={{
          backgroundImage:
            "radial-gradient(circle at 1px 1px, hsl(224 78% 51% / 0.04) 1px, transparent 0)",
          backgroundSize: "40px 40px",
        }}
      />
      <div
        className="fixed inset-0 pointer-events-none"
        style={{
          background: "radial-gradient(ellipse at center, hsl(224 78% 51% / 0.08) 0%, transparent 70%)",
        }}
      />

      <div className="relative w-full max-w-[420px]">
        <div className="flex justify-center mb-10">
          <span className="text-2xl font-semibold text-foreground">Voice QA</span>
        </div>

        {/* Card */}
        <div className="bg-card border border-border rounded-xl p-8 shadow-card">
          <h1 className="text-[22px] font-heading font-semibold text-foreground text-center mb-2">
            Welcome back
          </h1>
          <p className="text-body text-muted-foreground text-center mb-8">
            Sign in to access your testing dashboard
          </p>

          {/* Google Sign In */}
          <div className="flex justify-center">
            {import.meta.env.VITE_GOOGLE_CLIENT_ID ? (
              <GoogleLogin
                onSuccess={(credentialResponse) => {
                  if (credentialResponse.credential) {
                    login(credentialResponse.credential);
                  }
                }}
                onError={() => {
                  console.error("Google Sign-In failed");
                }}
                theme="filled_black"
                size="large"
                width="340"
                text="continue_with"
                shape="rectangular"
              />
            ) : import.meta.env.VITE_LOCAL_DEMO === "true" ? (
              <a href="/" className="text-primary hover:underline">
                Reopen the local workspace
              </a>
            ) : (
              <p>Set VITE_GOOGLE_CLIENT_ID in frontend/.env.local and restart Vite to enable sign-in.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
