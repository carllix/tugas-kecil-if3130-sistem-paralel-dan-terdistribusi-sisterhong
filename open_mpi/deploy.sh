#!/bin/sh

echo "Compiling open_mpi.cpp..."
mpic++ open_mpi.cpp -o mpi `pkg-config --cflags --libs opencv4`

echo "deploying to all nodes..."
# 
while read -r host; do
  scp ./mpi "$host:~/"
done < ../pdsh_hosts.txt