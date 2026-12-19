import { Bell, LogOut, Sun, Moon, CheckCircle, XCircle, AlertTriangle, Play, Loader2 } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "@/context/AuthContext";
import { useTheme } from "@/context/ThemeContext";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

function timeAgo(ts: string) {
  const diff = Date.now() - new Date(ts).getTime();
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}

function statusIcon(status: string) {
  if (status === "completed" || status === "evaluated") return <CheckCircle className="w-4 h-4 text-success flex-shrink-0" />;
  if (status === "failed") return <XCircle className="w-4 h-4 text-destructive flex-shrink-0" />;
  if (status === "running" || status === "pending") return <Loader2 className="w-4 h-4 text-primary animate-spin flex-shrink-0" />;
  if (status === "queued_for_review") return <AlertTriangle className="w-4 h-4 text-warning flex-shrink-0" />;
  return <Play className="w-4 h-4 text-muted-foreground flex-shrink-0" />;
}

function statusLabel(status: string) {
  if (status === "completed" || status === "evaluated") return "Completed";
  if (status === "failed") return "Failed";
  if (status === "running") return "Running";
  if (status === "pending") return "Pending";
  if (status === "queued_for_review") return "Needs Review";
  if (status === "awaiting_evaluation") return "Evaluating";
  return status;
}

export function TopBar({ title, subtitle, breadcrumb }: { title: string; subtitle?: string; breadcrumb?: string }) {
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const { theme, toggle: toggleTheme } = useTheme();

  const { data: runs } = useQuery({
    queryKey: ["runs"],
    queryFn: api.getRuns,
    staleTime: 15000,
  });

  const recentRuns = (runs || []).slice(0, 8);
  const activeCount = recentRuns.filter((r: any) => r.status === "running" || r.status === "pending" || r.status === "awaiting_evaluation").length;

  const handleLogout = () => {
    logout();
    navigate("/");
  };

  return (
    <header className="sticky top-0 z-40 border-b border-border bg-background/80 backdrop-blur-sm flex items-center justify-between px-8 py-4">
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-3">
          {breadcrumb && <span className="text-caption text-muted-foreground">{breadcrumb}</span>}
          <h1 className="text-[15px] font-heading font-semibold text-foreground bg-secondary/80 px-4 py-1.5 rounded-lg border border-border/50">{title}</h1>
        </div>
        {subtitle && <p className="text-caption text-muted-foreground hidden lg:block">{subtitle}</p>}
      </div>
      <div className="flex items-center gap-3">
        <button
          onClick={toggleTheme}
          className="w-9 h-9 rounded-md flex items-center justify-center text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
          title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
        >
          {theme === "dark" ? <Sun className="w-[18px] h-[18px]" /> : <Moon className="w-[18px] h-[18px]" />}
        </button>

        {/* Notifications dropdown */}
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button className="w-9 h-9 rounded-md flex items-center justify-center text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors relative">
              <Bell className="w-[18px] h-[18px]" />
              {activeCount > 0 && (
                <span className="absolute top-1 right-1 w-2.5 h-2.5 rounded-full bg-primary animate-pulse" />
              )}
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-80">
            <div className="px-3 py-2 flex items-center justify-between">
              <p className="text-body font-heading font-semibold text-foreground">Recent Activity</p>
              {activeCount > 0 && (
                <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-primary/10 text-primary">
                  {activeCount} active
                </span>
              )}
            </div>
            <DropdownMenuSeparator />
            {recentRuns.length === 0 ? (
              <div className="px-3 py-6 text-center">
                <Bell className="w-6 h-6 text-muted-foreground/30 mx-auto mb-2" />
                <p className="text-caption text-muted-foreground">No runs yet. Start a simulation to see activity here.</p>
              </div>
            ) : (
              recentRuns.map((run: any) => (
                <DropdownMenuItem
                  key={run.id}
                  onClick={() => navigate(`/runs/${run.id}`)}
                  className="px-3 py-2.5 cursor-pointer flex items-start gap-3"
                >
                  {statusIcon(run.status)}
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-body font-medium text-foreground truncate">
                        {statusLabel(run.status)}
                      </span>
                      <span className="text-[10px] text-muted-foreground flex-shrink-0">
                        {run.started_at ? timeAgo(run.started_at) : ""}
                      </span>
                    </div>
                    <p className="text-[11px] text-muted-foreground truncate font-mono">
                      {run.id?.slice(0, 8)}
                      {run.voice_enabled ? " · Voice" : " · Text"}
                    </p>
                  </div>
                </DropdownMenuItem>
              ))
            )}
            {recentRuns.length > 0 && (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  onClick={() => navigate("/runs")}
                  className="px-3 py-2 cursor-pointer justify-center text-caption text-primary hover:text-primary"
                >
                  View all runs
                </DropdownMenuItem>
              </>
            )}
          </DropdownMenuContent>
        </DropdownMenu>

        {/* User avatar dropdown */}
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button className="flex items-center gap-2 rounded-full focus:outline-none focus:ring-2 focus:ring-primary focus:ring-offset-2 focus:ring-offset-background">
              {user?.picture ? (
                <img
                  src={user.picture}
                  alt={user.name}
                  className="w-8 h-8 rounded-full object-cover border border-border"
                  referrerPolicy="no-referrer"
                />
              ) : (
                <div className="w-8 h-8 rounded-full bg-primary/20 flex items-center justify-center">
                  <span className="text-[13px] font-medium text-primary">
                    {user?.name?.charAt(0)?.toUpperCase() || "U"}
                  </span>
                </div>
              )}
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-56">
            {user && (
              <>
                <div className="px-3 py-2">
                  <p className="text-body font-medium text-foreground truncate">{user.name}</p>
                  <p className="text-caption text-muted-foreground truncate">{user.email}</p>
                </div>
                <DropdownMenuSeparator />
              </>
            )}
            <DropdownMenuItem onClick={handleLogout} className="text-destructive focus:text-destructive cursor-pointer">
              <LogOut className="w-4 h-4 mr-2" />
              Sign out
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </header>
  );
}
