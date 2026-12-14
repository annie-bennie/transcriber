class Transcriber < Formula
  desc "Local transcription with speaker separation and speech measurements"
  homepage "https://github.com/annie-bennie/transcriber"
  url "https://github.com/annie-bennie/transcriber/archive/8f62e5b475075be699669acf3991506e8be3d085.tar.gz"
  version "0.9.0"
  sha256 "c2b2292bbd6ee3ff8af18bfa8aa221de85fc60d1e6af87fc09fa3d49063a1aff"
  revision 1
  license "MIT"

  depends_on arch: :arm64
  depends_on :macos
  depends_on "python@3.11"
  allow_network_access! [:build, :postinstall]

  def install
    system Formula["python@3.11"].opt_bin/"python3.11", "-m", "venv", libexec
    system libexec/"bin/python", "-m", "pip", "wheel", "--no-deps", "-w", libexec, buildpath
    (bin/"transcribe").write <<~SH
      #!/bin/sh
      exec "#{libexec}/bin/transcribe" "$@"
    SH
  end

  # Install prebuilt extensions after Homebrew's dylib relocation pass.
  # Wheels such as tiktoken have no header space for a longer install name.
  def post_install
    system libexec/"bin/python", "-m", "pip", "install", "--no-cache-dir",
           libexec/"transcriber-#{version}-py3-none-any.whl"
    system libexec/"bin/python", "-m", "pip", "check"
  end

  test do
    assert_match "--format", shell_output("#{bin}/transcribe --help")
  end
end
