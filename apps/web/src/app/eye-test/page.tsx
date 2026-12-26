import type { Metadata } from "next";
import { Exam } from "@/components/exam/Exam";

export const metadata: Metadata = {
  title: "Test your eyes | RetinaScope AI",
  description: "Fifteen eye tests you can take at home. Nine of them estimate the power of your left and right eye in diopters, six look for signs of disease. Free, in your browser.",
};

export default function TestYourEyesPage() {
  return <Exam />;
}
