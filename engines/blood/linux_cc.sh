#!/bin/sh
# Blood calls this as clang when it builds for Linux. clang compiles. Zig links, because it brings
# the C library stubs of glibc 2.27, so the result does not depend on the computer that builds it.
#
# Blood 0.0.19 asks for TLS descriptors on x86-64. On older glibc their resolver can overwrite live
# vector registers (glibc bug 31372), so that option goes. Blood 0.0.21 no longer passes it.
tool=link
for a in "$@"; do [ "$a" = "-c" ] && tool=compile; done
n=$#; i=0
while [ $i -lt $n ]; do a=$1; shift; i=$((i+1))
  [ "$a" = "-mtls-dialect=gnu2" ] && continue
  [ $tool = compile ] && { set -- "$@" "$a"; continue; }
  case "$a" in
    --target=x86_64-*) set -- "$@" -target x86_64-linux-gnu.2.27;;
    --target=aarch64-*) set -- "$@" -target aarch64-linux-gnu.2.27;;
    # Zig's linker does not know these options.
    -Wl,--push-state|-Wl,--exclude-libs,ALL|-Wl,--pop-state|-Wl,-z,nopack-relative-relocs) ;;
    *) set -- "$@" "$a";;
  esac
done
[ $tool = compile ] && exec clang "$@"
exec "$JAXGSA_BLOOD_PYTHON" -m ziglang cc "$@" '-Wl,-rpath,$ORIGIN'
