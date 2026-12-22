import type { Metadata } from "next";
import { Reader } from "@/components/scan/Reader";

export const metadata: Metadata = {
  title: "Read a scan | RetinaScope AI",
  description: "Open a retinal OCT scan and see what the model finds, how sure it is and where it looked.",
};

export default function StudioPage() {
  return <Reader />;
}
