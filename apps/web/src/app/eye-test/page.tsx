import type { Metadata } from "next";
import { Exam } from "@/components/exam/Exam";

export const metadata: Metadata = {
  title: "Test your eyes | RetinaScope AI",
  description: "Check how sharply you see, how faint a shape you can make out, your color vision and the center of your sight. Free, in your browser.",
};

export default function TestYourEyesPage() {
  return <Exam />;
}
