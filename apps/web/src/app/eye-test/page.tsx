import type { Metadata } from "next";
import { Exam } from "@/components/exam/Exam";

export const metadata: Metadata = {
  title: "Test your eyes | RetinaScope AI",
  description: "Twelve eye tests you can take at home: sharpness, far sight, glasses power, astigmatism, reading, contrast, color, side vision and more. Free, in your browser.",
};

export default function TestYourEyesPage() {
  return <Exam />;
}
