import { FileText } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useNavigate } from "react-router-dom";

interface EmptyStateProps {
  icon?: React.ReactNode;
  title: string;
  description: string;
  actionLabel?: string;
  actionTo?: string;
  onAction?: () => void;
}

export function EmptyState({ icon, title, description, actionLabel, actionTo, onAction }: EmptyStateProps) {
  const navigate = useNavigate();
  return (
    <div className="flex flex-col items-center justify-center py-20 text-center">
      <div className="w-16 h-16 rounded-full bg-secondary flex items-center justify-center mb-6">
        {icon || <FileText className="w-8 h-8 text-muted-foreground" />}
      </div>
      <h3 className="text-h3 font-heading text-foreground mb-2">{title}</h3>
      <p className="text-body text-muted-foreground max-w-md mb-6">{description}</p>
      {actionLabel && (
        <Button onClick={() => (onAction ? onAction() : actionTo && navigate(actionTo))}>
          {actionLabel}
        </Button>
      )}
    </div>
  );
}
