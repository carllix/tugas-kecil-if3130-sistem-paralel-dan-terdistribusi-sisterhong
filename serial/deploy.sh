#!/bin/sh

g++ serial.cpp -o serial `pkg-config --cflags --libs opencv4`

echo "deploying to master"

read -r host < ../pdsh_hosts.txt
scp ./serial "$host:~/"