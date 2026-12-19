import { Link, useLocation } from "react-router-dom";
import { cn } from "@/lib/utils";
import {
  AudioLines,
  Coins,
  ClipboardCheck,
  Mic,
  Zap,
  PlayCircle,
  Bot,
  ChevronLeft,
  BarChart3,
  Settings,
} from "lucide-react";
import { useEffect, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import { useSidebar } from "@/context/SidebarContext";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";

function NavLink({
  to,
  icon: Icon,
  label,
  count,
  collapsed,
}: {
  to: string;
  icon: any;
  label: string;
  count?: number | null;
  collapsed: boolean;
}) {
  const location = useLocation();
  const isActive =
    to === "/pipeline"
      ? location.pathname === "/pipeline"
      : to === "/optimize"
        ? location.pathname === "/optimize" || location.pathname === "/"
        : location.pathname.startsWith(to);

  return (
    <Link
      to={to}
      className={cn(
        "flex items-center gap-3 px-3 py-2 rounded-md text-body transition-colors relative",
        isActive
          ? "text-foreground bg-secondary"
          : "text-muted-foreground hover:text-foreground hover:bg-secondary/50",
      )}
    >
      {isActive && (
        <div className="absolute left-0 top-1/2 -translate-y-1/2 w-[3px] h-5 bg-primary rounded-r" />
      )}
      <Icon className="w-[18px] h-[18px] flex-shrink-0" />
      {!collapsed && (
        <>
          <span className="flex-1">{label}</span>
          {count != null && count > 0 && (
            <Badge
              variant="secondary"
              className="ml-auto text-[10px] px-1.5 py-0 h-5 min-w-[20px] justify-center font-mono"
            >
              {count}
            </Badge>
          )}
        </>
      )}
    </Link>
  );
}

export function AppSidebar() {
  const { collapsed, toggle } = useSidebar();
  const { user } = useAuth();
  const [healthStatus, setHealthStatus] = useState<"ok" | "error" | "loading">("loading");

  const { data: runs } = useQuery({
    queryKey: ["runs"],
    queryFn: api.getRuns,
    staleTime: 30000,
    retry: false,
  });

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const BASE_URL = import.meta.env.VITE_API_URL || "";
        const res = await fetch(`${BASE_URL}/health`, { signal: AbortSignal.timeout(5000) });
        setHealthStatus(res.ok ? "ok" : "error");
      } catch {
        setHealthStatus("error");
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 30000);
    return () => clearInterval(interval);
  }, []);

  return (
    <aside
      className={cn(
        "fixed left-0 top-0 h-screen bg-background border-r border-border flex flex-col z-50 transition-all duration-200",
        collapsed ? "w-16" : "w-[260px]",
      )}
    >
      <div className="h-16 flex items-center px-4 border-b border-border gap-2.5">
        <Mic size={28} className="flex-shrink-0" />
        {!collapsed && (
          <span className="font-heading font-bold text-[22px] text-foreground tracking-tight leading-none">
            Voice QA
          </span>
        )}
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto py-3 px-2 space-y-1">
        <NavLink to="/studio" icon={AudioLines} label="Agent studio" collapsed={collapsed} />
        <NavLink to="/optimize" icon={Zap} label="Optimize" collapsed={collapsed} />
        <NavLink to="/costs" icon={Coins} label="Task costs" collapsed={collapsed} />
        <NavLink to="/review" icon={ClipboardCheck} label="Review" collapsed={collapsed} />
        <NavLink to="/dashboard" icon={BarChart3} label="Dashboard" collapsed={collapsed} />
        <NavLink to="/agents" icon={Bot} label="Agents" collapsed={collapsed} />
        <NavLink to="/runs" icon={PlayCircle} label="Runs" count={runs?.length} collapsed={collapsed} />
      </nav>

      {/* Settings */}
      <div className="px-2 pb-1">
        <NavLink to="/settings" icon={Settings} label="Settings" collapsed={collapsed} />
      </div>

      {/* Footer: User + Health + Collapse */}
      <div className="border-t border-border">
        {!collapsed && user && (
          <div className="px-4 py-2.5 flex items-center gap-3">
            {user.picture ? (
              <img
                src={user.picture}
                alt={user.name}
                className="w-7 h-7 rounded-full object-cover flex-shrink-0"
                referrerPolicy="no-referrer"
              />
            ) : (
              <div className="w-7 h-7 rounded-full bg-primary/20 flex items-center justify-center flex-shrink-0">
                <span className="text-[11px] font-medium text-primary">
                  {user.name?.charAt(0)?.toUpperCase()}
                </span>
              </div>
            )}
            <div className="min-w-0">
              <p className="text-[13px] font-medium text-foreground truncate">
                {user.given_name || user.name}
              </p>
              <p className="text-[11px] text-muted-foreground truncate">{user.email}</p>
            </div>
          </div>
        )}
        {!collapsed && (
          <Tooltip>
            <TooltipTrigger asChild>
              <div className="px-4 py-2 flex items-center gap-2 cursor-help">
                <div
                  className={cn(
                    "w-2 h-2 rounded-full",
                    healthStatus === "ok"
                      ? "bg-success"
                      : healthStatus === "error"
                        ? "bg-destructive"
                        : "bg-warning animate-pulse",
                  )}
                />
                <span className="text-caption text-muted-foreground">
                  {healthStatus === "ok"
                    ? "Backend Connected"
                    : healthStatus === "error"
                      ? "Backend Unreachable"
                      : "Checking..."}
                </span>
              </div>
            </TooltipTrigger>
            <TooltipContent side="right">
              <p className="text-[12px]">
                {healthStatus === "ok"
                  ? "API is responding at " + (import.meta.env.VITE_API_URL || "http://localhost:8000")
                  : "Cannot reach API. Check that the backend is running on port 8000."}
              </p>
            </TooltipContent>
          </Tooltip>
        )}
        <button
          onClick={toggle}
          className="w-full h-9 flex items-center justify-center text-muted-foreground hover:text-foreground transition-colors"
        >
          <ChevronLeft className={cn("w-4 h-4 transition-transform", collapsed && "rotate-180")} />
        </button>
      </div>
    </aside>
  );
}
