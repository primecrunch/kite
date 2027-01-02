# Settings for running kite's tests on one machine. Copy this file to tests/machines/NAME.sh and
# edit it; git ignores every file here but this one. tools/test.sh NAME then tests on that machine.

host=                 # its ssh name, such as user@server
dir=kite-tests        # the folder to build and test in, under the home folder
path=                 # added to the front of PATH, such as /usr/local/cuda/bin for nvcc
cmake_args=           # such as -DKITE_GWNUM_DIR=/path/to/gwnum, for a copy of your own
must_run=             # engines that have to be tested, such as "gwnum cuda": one missing is a failure

# pre_run runs on the machine after the build and before the tests, and post_run after them. Both run
# in one bash process (3.2 on a Mac), so post_run sees the variables pre_run sets. If pre_run fails
# there are no tests. post_run runs whatever happens, so it must cope with a pre_run that stopped
# half way, and a failure in it fails the run.
pre_run() {
    # for example, stop a service that uses the processor, and remember that it was running:
    #   systemctl --user is-active --quiet myservice || return 0
    #   was_running=1
    #   systemctl --user stop myservice
    :
}

post_run() {
    #   [ -z "$was_running" ] || systemctl --user start myservice
    :
}
