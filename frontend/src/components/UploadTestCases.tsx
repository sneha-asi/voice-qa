import { useRef } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { Upload } from "lucide-react";
import { Button } from "@/components/ui/button";
import { api, UploadTestCasesResponse } from "@/lib/api";

// Mirror the backend guardrails (routes/test_cases.py): .csv / .json / .xlsx, max 5 MB.
const ACCEPTED = ".csv,.json,.xlsx";

interface UploadTestCasesProps {
  /** Optional agent to link the imported test cases to. */
  agentId?: string;
  /** Caller email — forwarded so the backend can tag created_by. */
  userEmail?: string;
  /** Called after a successful upload (e.g. to refresh a list). */
  onUploaded?: (result: UploadTestCasesResponse) => void;
}

/**
 * bulk-import test cases from a file. Renders a single button that opens
 * the OS file picker; on pick it POSTs the file to /test-cases/upload and reports
 * the imported / failed counts (plus the first few row errors) via toasts.
 */
export function UploadTestCases({ agentId, userEmail, onUploaded }: UploadTestCasesProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const queryClient = useQueryClient();

  const mutation = useMutation({
    mutationFn: (file: File) => api.uploadTestCases(file, agentId, userEmail),
    onSuccess: (result) => {
      // Refresh any test-case lists that may be on screen.
      queryClient.invalidateQueries({ queryKey: ["test-cases"] });

      if (result.imported > 0) {
        const skipped = result.failed > 0 ? `, ${result.failed} skipped` : "";
        toast.success(`Imported ${result.imported} test case${result.imported === 1 ? "" : "s"}${skipped}`);
      } else {
        const failedNote = result.failed > 0 ? ` — ${result.failed} row${result.failed === 1 ? "" : "s"} failed` : "";
        toast.warning(`No test cases imported${failedNote}`);
      }

      // Surface the first few row errors so the user knows exactly what to fix.
      result.errors.slice(0, 3).forEach((e) => {
        const where = e.field ? `Row ${e.row}, "${e.field}"` : `Row ${e.row}`;
        toast.error(`${where}: ${e.message}`);
      });

      onUploaded?.(result);
    },
    onError: (err: Error) => {
      toast.error(err.message || "Upload failed");
    },
  });

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    // Reset the input so picking the SAME file again still fires onChange.
    e.target.value = "";
    if (file) mutation.mutate(file);
  };

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept={ACCEPTED}
        className="hidden"
        onChange={handleChange}
        data-testid="upload-test-cases-input"
      />
      <Button
        variant="outline"
        className="h-10 gap-1.5 font-normal text-body"
        onClick={() => fileInputRef.current?.click()}
        disabled={mutation.isPending}
        title="Import test cases from a CSV, JSON, or XLSX file (max 5 MB, 200 rows)"
      >
        <Upload className="w-4 h-4" />
        {mutation.isPending ? "Uploading..." : "Upload Test Cases"}
      </Button>
    </>
  );
}
